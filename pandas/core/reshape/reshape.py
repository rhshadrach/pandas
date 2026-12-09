from __future__ import annotations

import itertools
from typing import (
    TYPE_CHECKING,
    cast,
    overload,
)
import warnings

import numpy as np

from pandas._config.config import _global_config as config

from pandas._libs import lib
from pandas.errors import (
    Pandas4Warning,
    PerformanceWarning,
)
from pandas.util._decorators import cache_readonly
from pandas.util._exceptions import find_stack_level

from pandas.core.dtypes.cast import (
    find_common_type,
    maybe_promote,
)
from pandas.core.dtypes.common import (
    ensure_platform_int,
    is_integer,
)
from pandas.core.dtypes.dtypes import ExtensionDtype
from pandas.core.dtypes.missing import (
    isna,
    notna,
)

import pandas.core.algorithms as algos
from pandas.core.algorithms import (
    factorize,
    unique,
)
from pandas.core.arrays.categorical import factorize_from_iterable
from pandas.core.construction import ensure_wrapped_if_datetimelike
from pandas.core.frame import DataFrame
from pandas.core.indexes.api import (
    Index,
    MultiIndex,
    default_index,
)
from pandas.core.reshape.concat import concat
from pandas.core.series import Series
from pandas.core.sorting import (
    compress_group_index,
    get_group_index,
)

if TYPE_CHECKING:
    from pandas._typing import (
        ArrayLike,
        npt,
    )

    from pandas.core.arrays import ExtensionArray
    from pandas.core.indexes.frozen import FrozenList


def _number_groups(
    codes: list[npt.NDArray[np.signedinteger]], sizes: tuple[int, ...], sort: bool
) -> tuple[npt.NDArray[np.intp], int, npt.NDArray[np.intp]]:
    """
    Number the distinct combinations of codes.

    Parameters
    ----------
    codes : list of np.ndarray
        Codes of MultiIndex levels, all of the same length; -1 for NA.
    sizes : tuple of int
        Number of values in each of those levels.
    sort : bool
        If True, number the combinations lexicographically by code, with NA
        before every other value of its level. If False, number them in order
        of first appearance.

    Returns
    -------
    group_ids : np.ndarray[intp]
        For each entry, the number of its combination.
    ngroups : int
        Number of distinct combinations.
    representative : np.ndarray[intp]
        For each combination, the position of an entry that has it.
    """
    n = len(codes[0])
    ids = get_group_index(codes, sizes, sort=True, xnull=False)
    if sort and n and ids.max() < 4 * n:
        # Dense ids: numbering via bincount avoids a hash table.
        used = np.bincount(ids) > 0
        number = np.cumsum(used, dtype=np.intp) - 1
        group_ids = number[ids]
        ngroups = int(number[-1]) + 1
    else:
        comp_ids, obs_ids = compress_group_index(ids, sort=sort)
        group_ids = ensure_platform_int(comp_ids)
        ngroups = len(obs_ids)
    representative = np.empty(ngroups, dtype=np.intp)
    representative[group_ids] = np.arange(n, dtype=np.intp)
    return group_ids, ngroups, representative


class _Unstacker:
    """
    Helper class to unstack data / pivot with multi-level index

    Each entry of the index goes to the result row given by its values in the
    remaining levels and to the result column given by its values in the
    unstacked levels. When every cell of the result has an entry, and for
    extension arrays, the values are taken at ``source_positions``, which records
    the entry each cell comes from. Otherwise each value is written to its cell.

    Parameters
    ----------
    index : MultiIndex
    levels : list of int
        Level numbers to unstack, in the order they appear in the result
        columns. At least one level of ``index`` must remain.
    sort : bool
        If True, order the result rows lexicographically by the codes of the
        levels, with NA first. If False, order them by first appearance in
        ``index``.
    sort_columns : bool
        Same as sort, but for the result columns.

    Examples
    --------
    >>> index = pd.MultiIndex.from_tuples(
    ...     [("one", "a"), ("one", "b"), ("two", "a"), ("two", "b")]
    ... )
    >>> s = pd.Series(np.arange(1, 5, dtype=np.int64), index=index)
    >>> s
    one  a    1
         b    2
    two  a    3
         b    4
    dtype: int64

    >>> s.unstack(level=-1)
         a  b
    one  1  2
    two  3  4

    >>> s.unstack(level=0)
       one  two
    a    1    3
    b    2    4
    """

    def __init__(
        self, index: MultiIndex, levels: list[int], sort: bool, sort_columns: bool
    ) -> None:
        self.index = index
        self.clocs = levels
        self.rlocs = [i for i in range(index.nlevels) if i not in levels]

        sizes = [len(lev) for lev in index.levels]
        self.row_ids, ngroups, self._row_representative = _number_groups(
            [index.codes[i] for i in self.rlocs],
            tuple(sizes[i] for i in self.rlocs),
            sort,
        )
        self.col_ids, width, col_representative = _number_groups(
            [index.codes[i] for i in self.clocs],
            tuple(sizes[i] for i in self.clocs),
            sort_columns,
        )
        # Levels and codes of the unstacked levels for the columns of the result.
        self._col_levels = [index.levels[i] for i in self.clocs]
        self._col_codes = [index.codes[i][col_representative] for i in self.clocs]
        if len(self.clocs) == 1 and not sort_columns:
            # Store the level in the order of the result, so that the result
            # columns are lexsorted and can be sliced.
            (level,), (codes,) = self._col_levels, self._col_codes
            used = codes != -1
            self._col_levels = [level.take(codes[used])]
            self._col_codes = [np.where(used, np.cumsum(used) - 1, -1)]
        self.full_shape = ngroups, width

        if config["mode"]["performance_warnings"]:
            # GH#20601: warn when the result would have more cells than int32
            # can index. GH#26314: warn, don't raise.
            num_cells = ngroups * width
            if num_cells > np.iinfo(np.int32).max:
                warnings.warn(
                    f"The following operation may generate {num_cells} cells "
                    f"in the resulting pandas object.",
                    PerformanceWarning,
                    stacklevel=find_stack_level(),
                )

        self._make_selectors()

    def _make_selectors(self) -> None:
        """
        Locate each entry of the index in the result and check for duplicates.
        """
        length, width = self.full_shape
        n = len(self.index)
        # For each entry, its position in the raveled (width, length) result.
        self._block_order = self.col_ids * length + self.row_ids
        result_order = self.row_ids * width + self.col_ids
        self._is_presorted = bool((result_order[1:] > result_order[:-1]).all())
        if not self._is_presorted:
            # Entries in strictly increasing result order cannot repeat; otherwise
            # count the result cells actually filled.
            filled = np.zeros(width * length, dtype=bool)
            filled[self._block_order] = True
            if np.count_nonzero(filled) < n:
                raise ValueError("Index contains duplicate entries, cannot reshape")
        self.mask_all = n == length * width

    @cache_readonly
    def source_positions(self) -> npt.NDArray[np.intp]:
        """
        For each cell of the result, the position in self.index of the entry that
        lands there, or -1 if no entry does. Has shape (width, length), the layout
        of a Block of the result.
        """
        length, width = self.full_shape
        out = np.full(width * length, -1, dtype=np.intp)
        out[self._block_order] = np.arange(len(self.index), dtype=np.intp)
        return out.reshape(width, length)

    @cache_readonly
    def needs_masking(self) -> npt.NDArray[np.bool_]:
        """
        For each column of the result, whether some cell of it has no entry.
        """
        if self.mask_all:
            return np.zeros(self.full_shape[1], dtype=bool)
        return (self.source_positions == -1).any(axis=1)

    @cache_readonly
    def _is_reshape_only(self) -> bool:
        """
        Whether the result is a reshape of the values, i.e. every result cell is
        filled and the entries of self.index are already in result order.
        """
        # Note: index.is_monotonic_increasing would be wrong here: it reflects
        # tuple values, which can be monotonic while the codes are not (GH#65107).
        return self.mask_all and self._is_presorted and len(self.index) > 0

    def unstack_block_values(self, values, fill_value=None):
        """
        Unstack values laid out as in a Block, i.e. of shape (k, len(self.index)),
        into the Block layout of the result, (k * width, length).

        Result row ``c * width + j`` holds column ``j`` of the unstacked levels
        for value column ``c``.
        """
        length, width = self.full_shape
        k = values.shape[0]

        if self._is_reshape_only:
            return (
                values.reshape(k, length, width)
                .swapaxes(1, 2)
                .reshape(k * width, length)
            )

        if self.mask_all:
            indexer = self.source_positions.ravel()
            new_values = algos.take_nd(values, indexer, axis=1, allow_fill=False)
            return new_values.reshape(k * width, length)

        # Some cells have no entry: start from fill_value everywhere and write each
        # entry to its cell, which needs no work per missing cell beyond the fill.
        shape = (k, width * length)
        dtype = values.dtype
        if isinstance(dtype, ExtensionDtype):
            # GH#41875
            # We are assuming that fill_value can be held by this dtype,
            # unlike the non-EA case that promotes.
            new_values = dtype.construct_array_type()._empty(shape, dtype=dtype)
            new_values[:] = fill_value
            source, target = values._ndarray, new_values._ndarray
        else:
            new_dtype, fill_value = maybe_promote(dtype, fill_value)
            if new_dtype != dtype:
                if dtype.kind not in "iub" or not isna(fill_value):
                    warnings.warn(
                        # GH#12189, GH#53868
                        "Using a fill_value that cannot be held in the existing "
                        "dtype is deprecated and will raise in a future version.",
                        Pandas4Warning,
                        stacklevel=find_stack_level(),
                    )
                if dtype.kind in "mM":
                    # box to Timestamp or Timedelta
                    values = values.astype(new_dtype)
            target = np.empty(shape, dtype=new_dtype)
            target.fill(fill_value)
            source = values if isinstance(values, np.ndarray) else values._ndarray
            new_values = ensure_wrapped_if_datetimelike(target)

        for i in range(k):
            target[i, self._block_order] = source[i]
        return new_values.reshape(k * width, length)

    def unstacked_labels(self, as_multiindex: bool) -> Index:
        """
        Labels of the unstacked levels for each column of the result, for a
        single column of values.
        """
        names = [self.index.names[i] for i in self.clocs]
        if not as_multiindex:
            (level,), (codes,), (name,) = self._col_levels, self._col_codes, names
            return _take_with_na(level, codes).rename(name)
        return MultiIndex(
            levels=self._col_levels,
            codes=self._col_codes,
            names=names,
            verify_integrity=False,
        )

    def get_new_columns(self, value_columns: Index) -> MultiIndex:
        """
        Columns of the result: each of value_columns, repeated for each column
        of unstacked_labels.
        """
        width = self.full_shape[1]
        propagator = np.repeat(np.arange(len(value_columns)), width)

        new_levels: list[Index]
        if isinstance(value_columns, MultiIndex):
            new_levels = list(value_columns.levels)
            new_names = list(value_columns.names)
            new_codes = [lab.take(propagator) for lab in value_columns.codes]
        else:
            new_levels = [value_columns]
            new_names = [value_columns.name]
            new_codes = [propagator]

        new_levels.extend(self._col_levels)
        new_names.extend(self.index.names[i] for i in self.clocs)
        new_codes.extend(
            np.tile(codes, len(value_columns)) for codes in self._col_codes
        )
        return MultiIndex(
            levels=new_levels, codes=new_codes, names=new_names, verify_integrity=False
        )

    @cache_readonly
    def new_index(self) -> MultiIndex | Index:
        # Does not depend on values or value_columns
        index = self.index
        rep = self._row_representative
        if len(self.rlocs) == 1:
            (loc,) = self.rlocs
            return _take_with_na(index.levels[loc], index.codes[loc][rep]).rename(
                index.names[loc]
            )
        return MultiIndex(
            levels=[index.levels[i] for i in self.rlocs],
            codes=[index.codes[i][rep] for i in self.rlocs],
            names=[index.names[i] for i in self.rlocs],
            verify_integrity=False,
        ).remove_unused_levels()


def _take_with_na(level: Index, codes: npt.NDArray[np.intp]) -> Index:
    """Take codes from level, with NA for -1."""
    if lib.has_sentinel(codes, -1):
        level = level.insert(len(level), level._na_value)
    return level.take(codes)


@overload
def unstack(obj: Series, level, fill_value=..., sort: bool = ...) -> DataFrame: ...


@overload
def unstack(
    obj: Series | DataFrame, level, fill_value=..., sort: bool = ...
) -> Series | DataFrame: ...


def unstack(
    obj: Series | DataFrame, level, fill_value=None, sort: bool = True
) -> Series | DataFrame:
    index = obj.index
    # A list or tuple of one level is the same as that level. Any other list or
    # tuple unstacks its levels together.
    multiple = isinstance(level, (tuple, list)) and len(level) != 1
    if not multiple:
        level_list = list(level) if isinstance(level, (tuple, list)) else [level]
    elif len(level) == 0:
        return obj
    elif level in index.names:
        # GH 19966 Make sure if MultiIndexed index has tuple name, they will be
        # recognised as a whole
        level_list = [level]
    else:
        level_list = list(level)

    if not isinstance(index, MultiIndex):
        for lev in level_list:
            if multiple or not is_integer(lev):
                # check if level is valid
                index._get_level_number(lev)
        if isinstance(obj, DataFrame):
            return obj.T.stack()
        # GH 36113
        # Give nicer error messages when unstack a Series whose
        # Index is not a MultiIndex.
        raise ValueError(
            f"index must be a MultiIndex to unstack, {type(index)} was passed"
        )

    levels = [index._get_level_number(lev) for lev in level_list]

    if multiple and isinstance(obj, DataFrame) and isinstance(obj.columns, MultiIndex):
        # Unstacking one level at a time gives a column for every combination of
        # the values of the levels, including those that are not in the index.
        result: Series | DataFrame = obj
        while levels:
            val = levels.pop(0)
            result = result.unstack(val, fill_value=fill_value, sort=sort)
            levels = [v if v < val else v - 1 for v in levels]
        return result

    if len(set(levels)) == index.nlevels:
        # Nothing is left to label the rows.
        if isinstance(obj, Series):
            raise ValueError(
                "Cannot unstack all levels of the index of a Series; at least "
                "one level must remain"
            )
        obj = obj.copy(deep=False)
        obj.index = index._reorder_ilevels(levels)
        return obj.T.stack(list(range(index.nlevels)))

    # With multiple levels, or a level given by a tuple name, the columns are in
    # order of first appearance regardless of sort.
    unstacker = _Unstacker(index, levels, sort=sort, sort_columns=sort and not multiple)
    if isinstance(obj, Series):
        mgr = obj.to_frame()._mgr.unstack(unstacker, fill_value=fill_value)
        mgr.set_axis(0, unstacker.unstacked_labels(as_multiindex=multiple))
        return obj._constructor_expanddim_from_mgr(mgr, axes=mgr.axes)
    mgr = obj._mgr.unstack(unstacker, fill_value=fill_value)
    return obj._constructor_from_mgr(mgr, axes=mgr.axes)


def stack(
    frame: DataFrame, level=-1, dropna: bool = True, sort: bool = True
) -> Series | DataFrame:
    """
    Convert DataFrame to Series with multi-level Index. Columns become the
    second level of the resulting hierarchical index

    Returns
    -------
    stacked : Series or DataFrame
    """

    def stack_factorize(index):
        if index.is_unique:
            return index, np.arange(len(index))
        codes, categories = factorize_from_iterable(index)
        return categories, codes

    N, K = frame.shape

    # Will also convert negative level numbers and check if out of bounds.
    level_num = frame.columns._get_level_number(level)

    if isinstance(frame.columns, MultiIndex):
        return _stack_multi_columns(
            frame, level_num=level_num, dropna=dropna, sort=sort
        )
    elif isinstance(frame.index, MultiIndex):
        new_levels = list(frame.index.levels)
        new_codes = [lab.repeat(K) for lab in frame.index.codes]

        clev, clab = stack_factorize(frame.columns)
        new_levels.append(clev)
        new_codes.append(np.tile(clab, N).ravel())

        new_names = list(frame.index.names)
        new_names.append(frame.columns.name)
        new_index = MultiIndex(
            levels=new_levels, codes=new_codes, names=new_names, verify_integrity=False
        )
    else:
        levels, (ilab, clab) = zip(
            *map(stack_factorize, (frame.index, frame.columns)), strict=True
        )
        codes = ilab.repeat(K), np.tile(clab, N).ravel()
        new_index = MultiIndex(
            levels=levels,
            codes=codes,
            names=[frame.index.name, frame.columns.name],
            verify_integrity=False,
        )

    new_values: ArrayLike
    if not frame.empty and frame._is_homogeneous_type:
        # For homogeneous EAs, frame._values will coerce to object. So
        # we concatenate instead.
        dtypes = list(frame.dtypes._values)
        dtype = dtypes[0]

        if isinstance(dtype, ExtensionDtype):
            arr = dtype.construct_array_type()
            new_values = arr._concat_same_type(
                [col._values for _, col in frame.items()]
            )
            new_values = _reorder_for_extension_array_stack(new_values, N, K)
        else:
            # homogeneous, non-EA
            new_values = frame._values.ravel()

    else:
        # non-homogeneous
        new_values = frame._values.ravel()

    if dropna:
        mask = notna(new_values)
        new_values = new_values[mask]
        new_index = new_index[mask]

    return frame._constructor_sliced(new_values, index=new_index)


def stack_multiple(frame: DataFrame, level, dropna: bool = True, sort: bool = True):
    # If all passed levels match up to column names, no
    # ambiguity about what to do
    if all(lev in frame.columns.names for lev in level):
        result = frame
        for lev in level:
            # error: Incompatible types in assignment (expression has type
            # "Series | DataFrame", variable has type "DataFrame")
            result = stack(result, lev, dropna=dropna, sort=sort)  # type: ignore[assignment]

    # Otherwise, level numbers may change as each successive level is stacked
    elif all(isinstance(lev, int) for lev in level):
        # As each stack is done, the level numbers decrease, so we need
        #  to account for that when level is a sequence of ints
        result = frame
        # _get_level_number() checks level numbers are in range and converts
        # negative numbers to positive
        level = [frame.columns._get_level_number(lev) for lev in level]

        while level:
            lev = level.pop(0)
            # error: Incompatible types in assignment (expression has type
            # "Series | DataFrame", variable has type "DataFrame")
            result = stack(result, lev, dropna=dropna, sort=sort)  # type: ignore[assignment]
            # Decrement all level numbers greater than current, as these
            # have now shifted down by one
            level = [v if v <= lev else v - 1 for v in level]

    else:
        raise ValueError(
            "level should contain all level names or all level "
            "numbers, not a mixture of the two."
        )

    return result


def _stack_multi_column_index(columns: MultiIndex) -> MultiIndex | Index:
    """Creates a MultiIndex from the first N-1 levels of this MultiIndex."""
    if len(columns.levels) <= 2:
        return columns.levels[0]._rename(name=columns.names[0])

    levs = (
        [lev[c] if c >= 0 else None for c in codes]
        for lev, codes in zip(columns.levels[:-1], columns.codes[:-1], strict=True)
    )

    # Remove duplicate tuples in the MultiIndex.
    tuples = zip(*levs, strict=True)
    unique_tuples = (key for key, _ in itertools.groupby(tuples))
    new_levs = zip(*unique_tuples, strict=True)

    # The dtype of each level must be explicitly set to avoid inferring the wrong type.
    # See GH-36991.
    return MultiIndex.from_arrays(
        [
            # Not all indices can accept None values.
            Index(new_lev, dtype=lev.dtype) if None not in new_lev else new_lev
            for new_lev, lev in zip(new_levs, columns.levels[:-1], strict=True)
        ],
        names=columns.names[:-1],
    )


def _stack_multi_columns(
    frame: DataFrame, level_num: int = -1, dropna: bool = True, sort: bool = True
) -> DataFrame:
    def _convert_level_number(level_num: int, columns: Index):
        """
        Logic for converting the level number to something we can safely pass
        to swaplevel.

        If `level_num` matches a column name return the name from
        position `level_num`, otherwise return `level_num`.
        """
        if level_num in columns.names:
            return columns.names[level_num]

        return level_num

    this = frame.copy(deep=False)
    mi_cols = this.columns  # cast(MultiIndex, this.columns)
    assert isinstance(mi_cols, MultiIndex)  # caller is responsible

    # this makes life much simpler
    if level_num != mi_cols.nlevels - 1:
        # roll levels to put selected level at end
        roll_columns = mi_cols
        for i in range(level_num, mi_cols.nlevels - 1):
            # Need to check if the ints conflict with level names
            lev1 = _convert_level_number(i, roll_columns)
            lev2 = _convert_level_number(i + 1, roll_columns)
            roll_columns = roll_columns.swaplevel(lev1, lev2)
        this.columns = mi_cols = roll_columns

    if not mi_cols._is_lexsorted() and sort:
        # Workaround the edge case where 0 is one of the column names,
        # which interferes with trying to sort based on the first
        # level
        level_to_sort = _convert_level_number(0, mi_cols)
        this = this.sort_index(level=level_to_sort, axis=1)
        mi_cols = this.columns

    mi_cols = cast("MultiIndex", mi_cols)
    new_columns = _stack_multi_column_index(mi_cols)

    # time to ravel the values
    new_data = {}
    level_vals = mi_cols.levels[-1]
    level_codes = unique(mi_cols.codes[-1])
    if sort:
        level_codes = np.sort(level_codes)
    level_vals_nan = level_vals.insert(len(level_vals), None)

    level_vals_used = np.take(level_vals_nan, level_codes)
    levsize = len(level_codes)
    drop_cols = []
    for key in new_columns:
        try:
            loc = this.columns.get_loc(key)
        except KeyError:
            drop_cols.append(key)
            continue

        # can make more efficient?
        # we almost always return a slice
        # but if unsorted can get a boolean
        # indexer
        if not isinstance(loc, slice):
            slice_len = len(loc)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
        else:
            slice_len = loc.stop - loc.start

        if slice_len != levsize:
            chunk = this.loc[:, this.columns[loc]]
            chunk.columns = level_vals_nan.take(chunk.columns.codes[-1])
            value_slice = chunk.reindex(columns=level_vals_used).values
        else:
            subset = this.iloc[:, loc]
            dtype = find_common_type(subset.dtypes.tolist())
            if isinstance(dtype, ExtensionDtype):
                # TODO(EA2D): won't need special case, can go through .values
                #  paths below (might change to ._values)
                value_slice = dtype.construct_array_type()._concat_same_type(
                    [x._values.astype(dtype, copy=False) for _, x in subset.items()]
                )
                N, K = subset.shape
                idx = np.arange(N * K).reshape(K, N).T.reshape(-1)
                value_slice = value_slice.take(idx)
            else:
                value_slice = subset.values

        if value_slice.ndim > 1:
            # i.e. not extension
            value_slice = value_slice.ravel()

        new_data[key] = value_slice

    if len(drop_cols) > 0:
        new_columns = new_columns.difference(drop_cols)

    N = len(this)

    if isinstance(this.index, MultiIndex):
        new_levels = list(this.index.levels)
        new_names = list(this.index.names)
        new_codes = [lab.repeat(levsize) for lab in this.index.codes]
    else:
        old_codes, old_levels = factorize_from_iterable(this.index)
        new_levels = [old_levels]
        new_codes = [old_codes.repeat(levsize)]
        new_names = [this.index.name]  # something better?

    new_levels.append(level_vals)
    new_codes.append(np.tile(level_codes, N))
    new_names.append(frame.columns.names[level_num])

    new_index = MultiIndex(
        levels=new_levels, codes=new_codes, names=new_names, verify_integrity=False
    )

    result = frame._constructor(new_data, index=new_index, columns=new_columns)

    if frame.columns.nlevels > 1:
        desired_columns = frame.columns._drop_level_numbers([level_num]).unique()
        if not result.columns.equals(desired_columns):
            result = result[desired_columns]

    # more efficient way to go about this? can do the whole masking biz but
    # will only save a small amount of time...
    if dropna:
        result = result.dropna(axis=0, how="all")

    return result


def _reorder_for_extension_array_stack(
    arr: ExtensionArray, n_rows: int, n_columns: int
) -> ExtensionArray:
    """
    Re-orders the values when stacking multiple extension-arrays.

    The indirect stacking method used for EAs requires a followup
    take to get the order correct.

    Parameters
    ----------
    arr : ExtensionArray
    n_rows, n_columns : int
        The number of rows and columns in the original DataFrame.

    Returns
    -------
    taken : ExtensionArray
        The original `arr` with elements re-ordered appropriately

    Examples
    --------
    >>> arr = np.array(["a", "b", "c", "d", "e", "f"])
    >>> _reorder_for_extension_array_stack(arr, 2, 3)
    array(['a', 'c', 'e', 'b', 'd', 'f'], dtype='<U1')

    >>> _reorder_for_extension_array_stack(arr, 3, 2)
    array(['a', 'd', 'b', 'e', 'c', 'f'], dtype='<U1')
    """
    # final take to get the order correct.
    # idx is an indexer like
    # [c0r0, c1r0, c2r0, ...,
    #  c0r1, c1r1, c2r1, ...]
    idx = np.arange(n_rows * n_columns).reshape(n_columns, n_rows).T.reshape(-1)
    return arr.take(idx)


def stack_v3(frame: DataFrame, level: list[int]) -> Series | DataFrame:
    if frame.columns.nunique() != len(frame.columns):
        raise ValueError("Columns with duplicate values are not supported in stack")
    if len(set(level)) != len(level):
        raise ValueError(
            f"level should not contain duplicate values, got level numbers {level}"
        )
    if not len(level):
        return frame
    set_levels = set(level)
    stack_cols = frame.columns._drop_level_numbers(
        [k for k in range(frame.columns.nlevels - 1, -1, -1) if k not in set_levels]
    )

    result: Series | DataFrame
    if not isinstance(frame.columns, MultiIndex):
        # GH#58817 Fast path when we're stacking the columns of a non-MultiIndex.
        # When columns are homogeneous EAs, we pass through object
        # dtype but this is still slightly faster than the normal path.
        if len(frame.columns) > 0 and frame._is_homogeneous_type:
            dtype = frame._mgr.blocks[0].dtype
        else:
            dtype = None
        result = frame._constructor_sliced(
            frame._values.reshape(-1, order="F"), dtype=dtype
        )
    else:
        result = stack_reshape(frame, level, set_levels, stack_cols)

    # Construct the correct MultiIndex by combining the frame's index and
    # stacked columns.
    ratio = 0 if frame.empty else len(result) // len(frame)

    index_levels: list[Index | np.ndarray] | FrozenList
    if isinstance(frame.index, MultiIndex):
        index_levels = frame.index.levels
        index_codes = list(np.tile(frame.index.codes, (1, ratio)))
    else:
        codes, uniques = factorize(frame.index)
        index_levels = [uniques]
        index_codes = list(np.tile(codes, (1, ratio)))

    if len(level) > 1:
        # Arrange columns in the order we want to take them, e.g. level=[2, 0, 1]
        sorter = np.argsort(level)
        assert isinstance(stack_cols, MultiIndex)
        ordered_stack_cols = stack_cols._reorder_ilevels(sorter)
    else:
        ordered_stack_cols = stack_cols  # type: ignore[assignment]
    ordered_stack_cols_unique = ordered_stack_cols.unique()
    if isinstance(ordered_stack_cols, MultiIndex):
        column_levels = ordered_stack_cols.levels
        column_codes = ordered_stack_cols.drop_duplicates().codes
    else:
        codes, uniques = factorize(ordered_stack_cols_unique)
        column_levels = [uniques]
        column_codes = [codes]

    # error: Incompatible types in assignment (expression has type "list[ndarray[Any,
    # dtype[Any]]]", variable has type "FrozenList")
    column_codes = [np.repeat(codes, len(frame)) for codes in column_codes]  # type: ignore[assignment]
    result.index = MultiIndex(
        levels=index_levels + column_levels,
        codes=index_codes + column_codes,
        names=frame.index.names + list(ordered_stack_cols.names),
        verify_integrity=False,
    )

    # sort result, but faster than calling sort_index since we know the order we need
    len_df = len(frame)
    n_uniques = len(ordered_stack_cols_unique)
    indexer = np.arange(n_uniques)
    idxs = np.tile(len_df * indexer, len_df) + np.repeat(np.arange(len_df), n_uniques)
    result = result.take(idxs)

    # Reshape/rename if needed and dropna
    if result.ndim == 2 and frame.columns.nlevels == len(level):
        if len(result.columns) == 0:
            result = Series(index=result.index)
        else:
            result = result.iloc[:, 0]
    if result.ndim == 1:
        result.name = None

    return result


def stack_reshape(
    frame: DataFrame, level: list[int], set_levels: set[int], stack_cols: Index
) -> Series | DataFrame:
    """Reshape the data of a frame for stack.

    This function takes care of most of the work that stack needs to do. Caller
    will sort the result once the appropriate index is set.

    Parameters
    ----------
    frame: DataFrame
        DataFrame that is to be stacked.
    level: list of ints.
        Levels of the columns to stack.
    set_levels: set of ints.
        Same as level, but as a set.
    stack_cols: Index.
        Columns of the result when the DataFrame is stacked.

    Returns
    -------
    The data of behind the stacked DataFrame.
    """
    # non-MultIndex takes a fast path.
    assert isinstance(frame.columns, MultiIndex)
    # If we need to drop `level` from columns, it needs to be in descending order
    drop_levnums = sorted(level, reverse=True)

    # Grab data for each unique index to be stacked
    buf = []
    for idx in stack_cols.unique():
        if len(frame.columns) == 1:
            data = frame.copy(deep=False)
        else:
            # Take the data from frame corresponding to this idx value
            if len(level) == 1:
                idx = (idx,)
            gen = iter(idx)
            column_indexer = tuple(
                next(gen) if k in set_levels else slice(None)
                for k in range(frame.columns.nlevels)
            )
            data = frame.loc[:, column_indexer]

        if len(level) < frame.columns.nlevels:
            data.columns = data.columns._drop_level_numbers(drop_levnums)
        elif stack_cols.nlevels == 1:
            if data.ndim == 1:
                data.name = 0
            else:
                data.columns = default_index(len(data.columns))
        buf.append(data)

    if len(buf) > 0 and not frame.empty:
        result = concat(buf, ignore_index=True)
    else:
        # input is empty
        if len(level) < frame.columns.nlevels:
            # concat column order may be different from dropping the levels
            new_columns = frame.columns._drop_level_numbers(drop_levnums).unique()
        else:
            new_columns = [0]  # type: ignore[assignment]
        result = DataFrame(columns=new_columns, dtype=frame._values.dtype)

    if len(level) < frame.columns.nlevels:
        # concat column order may be different from dropping the levels
        desired_columns = frame.columns._drop_level_numbers(drop_levnums).unique()
        if not result.columns.equals(desired_columns):
            result = result[desired_columns]

    return result
