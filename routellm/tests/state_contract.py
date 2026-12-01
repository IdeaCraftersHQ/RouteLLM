"""The behaviour every state store backend must have.

Import `StateStoreContract` and subclass it with a `store` fixture that
yields an open, empty store; pytest then runs every case below against
that backend. The memory backend runs it in `test_state_store.py`; a
backend added later runs the same cases, so a gap shows up as a failing
test rather than as overspend in production.

Expiry is checked with real time and short TTLs, since a shared backend
keeps its own clock. The contention cases start many tasks at once on
one key: a backend that reads, then writes after an await, loses updates
and fails them.
"""

import asyncio

import pytest

from routellm.state import StateUnavailable

#: Seconds an entry lives in the expiry cases, and how long they wait.
SHORT_TTL = 0.2
PAST_TTL = 0.4

INT64_MAX = 2**63 - 1
INT64_MIN = -(2**63)


class StateStoreContract:
    """Cases for one backend; the subclass provides a `store` fixture."""

    # -- get / put / delete ---------------------------------------------

    @pytest.mark.asyncio
    async def test_absent_key_reads_none(self, store):
        assert await store.get("nothing") is None

    @pytest.mark.asyncio
    async def test_put_then_get_returns_the_bytes(self, store):
        await store.put("a", b"one")
        assert await store.get("a") == b"one"
        await store.put("a", b"two")
        assert await store.get("a") == b"two"

    @pytest.mark.asyncio
    async def test_an_empty_value_is_present(self, store):
        await store.put("a", b"")
        assert await store.get("a") == b""

    @pytest.mark.asyncio
    async def test_delete_removes_and_tolerates_an_absent_key(self, store):
        await store.put("a", b"one")
        await store.delete("a")
        await store.delete("a")
        assert await store.get("a") is None

    @pytest.mark.asyncio
    async def test_values_must_be_bytes(self, store):
        with pytest.raises(TypeError):
            await store.put("a", "text")

    @pytest.mark.asyncio
    async def test_get_many_returns_only_present_keys(self, store):
        await store.put("a", b"1")
        await store.put("b", b"2")
        assert await store.get_many(["a", "b", "c"]) == {"a": b"1", "b": b"2"}
        assert await store.get_many([]) == {}

    @pytest.mark.asyncio
    async def test_list_returns_the_keys_under_a_prefix_sorted(self, store):
        for key in ("cool/b", "cool/a", "trip/a", "coolness"):
            await store.put(key, b"x")
        assert await store.list("cool/") == ["cool/a", "cool/b"]
        assert await store.list("") == ["cool/a", "cool/b", "coolness", "trip/a"]

    # -- expiry -----------------------------------------------------------

    @pytest.mark.asyncio
    async def test_an_expired_entry_is_absent_everywhere(self, store):
        await store.put("gone", b"x", ttl_s=SHORT_TTL)
        await store.put("kept", b"y")
        assert await store.get("gone") == b"x"
        await asyncio.sleep(PAST_TTL)
        assert await store.get("gone") is None
        assert await store.get_many(["gone", "kept"]) == {"kept": b"y"}
        assert await store.list("") == ["kept"]

    @pytest.mark.asyncio
    async def test_a_put_without_ttl_clears_an_earlier_expiry(self, store):
        await store.put("a", b"x", ttl_s=SHORT_TTL)
        await store.put("a", b"y")
        await asyncio.sleep(PAST_TTL)
        assert await store.get("a") == b"y"

    @pytest.mark.asyncio
    async def test_a_ttl_must_be_positive(self, store):
        with pytest.raises(ValueError):
            await store.put("a", b"x", ttl_s=0)

    @pytest.mark.asyncio
    async def test_an_infinite_ttl_means_no_expiry(self, store):
        inf = float("inf")
        await store.put("a", b"x", ttl_s=inf)
        assert await store.cas("b", None, b"y", ttl_s=inf)
        assert await store.incr("c", 1, ttl_s=inf) == (1, True)
        assert await store.get_many(["a", "b", "c"]) == {"a": b"x", "b": b"y", "c": b"1"}

    # -- compare and swap -------------------------------------------------

    @pytest.mark.asyncio
    async def test_cas_with_none_creates_only_when_absent(self, store):
        assert await store.cas("a", None, b"first")
        assert not await store.cas("a", None, b"second")
        assert await store.get("a") == b"first"

    @pytest.mark.asyncio
    async def test_cas_swaps_only_on_the_expected_bytes(self, store):
        await store.put("a", b"one")
        assert await store.cas("a", b"one", b"two")
        assert not await store.cas("a", b"one", b"three")
        assert await store.get("a") == b"two"

    @pytest.mark.asyncio
    async def test_cas_compares_exact_bytes(self, store):
        await store.put("a", b"one")
        assert not await store.cas("a", b"on", b"x")
        assert not await store.cas("a", b"one ", b"x")
        assert not await store.cas("a", b"", b"x")
        assert await store.get("a") == b"one"

    @pytest.mark.asyncio
    async def test_cas_tells_an_empty_value_from_an_absent_key(self, store):
        await store.put("a", b"")
        assert not await store.cas("a", None, b"x")
        assert await store.cas("a", b"", b"x")
        assert not await store.cas("b", b"", b"x")
        assert await store.get("b") is None

    @pytest.mark.asyncio
    async def test_cas_compares_values_so_equal_bytes_rewritten_still_match(self, store):
        # The ABA limit: equal bytes written twice compare equal.
        await store.put("a", b"same")
        await store.put("a", b"other")
        await store.put("a", b"same")
        assert await store.cas("a", b"same", b"next")

    @pytest.mark.asyncio
    async def test_cas_on_an_absent_key_expecting_bytes_fails(self, store):
        assert not await store.cas("a", b"x", b"y")
        assert await store.get("a") is None

    @pytest.mark.asyncio
    async def test_an_expired_entry_counts_as_absent_for_cas(self, store):
        await store.put("a", b"old", ttl_s=SHORT_TTL)
        await asyncio.sleep(PAST_TTL)
        assert not await store.cas("a", b"old", b"stale")
        assert await store.cas("a", None, b"new")
        assert await store.get("a") == b"new"

    @pytest.mark.asyncio
    async def test_a_refused_cas_keeps_the_entry_and_its_expiry(self, store):
        await store.put("a", b"x", ttl_s=SHORT_TTL)
        assert not await store.cas("a", b"y", b"z")
        await asyncio.sleep(PAST_TTL)
        assert await store.get("a") is None

    @pytest.mark.asyncio
    async def test_cas_sets_the_ttl_it_is_given(self, store):
        assert await store.cas("a", None, b"x", ttl_s=SHORT_TTL)
        await asyncio.sleep(PAST_TTL)
        assert await store.get("a") is None

    @pytest.mark.asyncio
    async def test_cas_without_ttl_clears_the_old_expiry(self, store):
        await store.put("a", b"x", ttl_s=SHORT_TTL)
        assert await store.cas("a", b"x", b"y")
        await asyncio.sleep(PAST_TTL)
        assert await store.get("a") == b"y"

    @pytest.mark.asyncio
    async def test_concurrent_create_has_exactly_one_winner(self, store):
        wins = await asyncio.gather(*(store.cas("lease", None, b"%d" % i) for i in range(50)))
        assert wins.count(True) == 1

    @pytest.mark.asyncio
    async def test_concurrent_cas_loops_lose_no_update(self, store):
        await store.put("n", b"0")

        async def bump():
            while True:
                cur = await store.get("n")
                if await store.cas("n", cur, b"%d" % (int(cur) + 1)):
                    return
                await asyncio.sleep(0)

        await asyncio.gather(*(bump() for _ in range(40)))
        assert await store.get("n") == b"40"

    # -- increment --------------------------------------------------------

    @pytest.mark.asyncio
    async def test_incr_starts_an_absent_key_at_zero(self, store):
        assert await store.incr("c", 5) == (5, True)
        assert await store.incr("c", 2) == (7, True)

    @pytest.mark.asyncio
    async def test_incr_stores_canonical_decimal_bytes(self, store):
        await store.incr("c", 7)
        assert await store.get("c") == b"7"
        await store.incr("c", -10)
        assert await store.get("c") == b"-3"
        await store.incr("c", 3)
        assert await store.get("c") == b"0"

    @pytest.mark.asyncio
    async def test_incr_bytes_serve_as_a_cas_expectation(self, store):
        await store.incr("c", 41)
        assert await store.cas("c", await store.get("c"), b"100")
        assert await store.incr("c", 1) == (101, True)

    @pytest.mark.asyncio
    async def test_incr_reads_a_counter_written_by_put(self, store):
        await store.put("c", b"-12")
        assert await store.incr("c", 2) == (-10, True)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "value", [b"+1", b" 1", b"1 ", b"01", b"-0", b"1.0", b"", b"abc", b"--1", b"0x1"]
    )
    async def test_incr_on_a_non_canonical_value_raises_and_changes_nothing(self, store, value):
        await store.put("c", value)
        with pytest.raises(ValueError):
            await store.incr("c", 1)
        assert await store.get("c") == value

    @pytest.mark.asyncio
    async def test_incr_takes_negative_deltas(self, store):
        await store.incr("c", 3)
        assert await store.incr("c", -5) == (-2, True)

    @pytest.mark.asyncio
    async def test_incr_up_to_the_ceiling_applies(self, store):
        assert await store.incr("c", 10, ceiling=10) == (10, True)

    @pytest.mark.asyncio
    async def test_incr_past_the_ceiling_is_refused_and_changes_nothing(self, store):
        await store.incr("c", 8)
        assert await store.incr("c", 3, ceiling=10) == (8, False)
        assert await store.get("c") == b"8"

    @pytest.mark.asyncio
    async def test_a_refused_incr_does_not_create_the_key(self, store):
        assert await store.incr("c", 3, ceiling=2) == (0, False)
        assert await store.get("c") is None

    @pytest.mark.asyncio
    async def test_a_negative_or_zero_delta_applies_even_above_the_ceiling(self, store):
        await store.incr("c", 9)
        assert await store.incr("c", -1, ceiling=5) == (8, True)
        assert await store.incr("c", 0, ceiling=5) == (8, True)

    @pytest.mark.asyncio
    async def test_incr_reaches_the_64_bit_limits(self, store):
        assert await store.incr("hi", INT64_MAX) == (INT64_MAX, True)
        assert await store.incr("lo", INT64_MIN) == (INT64_MIN, True)

    @pytest.mark.asyncio
    async def test_overflow_raises_and_changes_nothing(self, store):
        await store.incr("c", INT64_MAX)
        with pytest.raises(ValueError):
            await store.incr("c", 1)
        await store.incr("d", INT64_MIN)
        with pytest.raises(ValueError):
            await store.incr("d", -1)
        assert await store.get("c") == b"%d" % INT64_MAX
        assert await store.get("d") == b"%d" % INT64_MIN

    @pytest.mark.asyncio
    async def test_overflow_is_checked_before_the_ceiling(self, store):
        await store.incr("c", INT64_MAX - 1)
        with pytest.raises(ValueError):
            await store.incr("c", 5, ceiling=10)

    @pytest.mark.asyncio
    async def test_a_value_beyond_64_bits_is_not_a_counter(self, store):
        await store.put("c", b"%d" % (INT64_MAX + 1))
        with pytest.raises(ValueError):
            await store.incr("c", -1)

    @pytest.mark.asyncio
    async def test_incr_ttl_applies_only_when_it_creates_the_key(self, store):
        # A fixed window: later increments, whatever TTL they pass, keep
        # the expiry set when the counter was created.
        await store.incr("minute", 1, ttl_s=SHORT_TTL)
        await store.incr("minute", 1, ttl_s=60)
        await store.incr("minute", 1)
        await asyncio.sleep(PAST_TTL)
        assert await store.get("minute") is None
        # Expired counts as absent: the next window starts from zero.
        assert await store.incr("minute", 1, ttl_s=60) == (1, True)

    @pytest.mark.asyncio
    async def test_incr_does_not_add_a_ttl_to_a_live_counter(self, store):
        await store.incr("c", 1)
        await store.incr("c", 1, ttl_s=SHORT_TTL)
        await asyncio.sleep(PAST_TTL)
        assert await store.get("c") == b"2"

    @pytest.mark.asyncio
    async def test_concurrent_incr_lands_exactly(self, store):
        async def worker():
            for _ in range(20):
                await store.incr("c", 1)

        await asyncio.gather(*(worker() for _ in range(50)))
        assert await store.get("c") == b"1000"

    @pytest.mark.asyncio
    async def test_concurrent_bounded_incr_never_exceeds_the_ceiling(self, store):
        results = await asyncio.gather(*(store.incr("budget", 3, ceiling=100) for _ in range(80)))
        applied = [value for value, ok in results if ok]
        assert len(applied) == 33
        assert max(applied) == 99
        assert all(value <= 100 for value, _ in results)
        assert await store.get("budget") == b"99"

    # -- failure ----------------------------------------------------------

    @pytest.mark.asyncio
    async def test_a_closed_store_fails_saying_it_changed_nothing(self, store):
        await store.put("a", b"x")
        await store.close()
        calls = (
            lambda: store.get("a"),
            lambda: store.put("a", b"y"),
            lambda: store.cas("a", b"x", b"y"),
            lambda: store.incr("c", 1, ceiling=10),
        )
        for call in calls:
            with pytest.raises(StateUnavailable) as failure:
                await call()
            assert failure.value.unchanged is True
