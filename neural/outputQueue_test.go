package neural

import (
	"testing"
)

// helper: collect all times from the queue into a slice
func collectTimes(q *OutputQueue) []uint32 {
	var result []uint32
	r := q.Times()
	for !r.Empty() {
		result = append(result, r.Front())
		r.PopFront()
	}
	return result
}

func TestAppendAndIterate(t *testing.T) {
	var q OutputQueue
	q.Init(100)

	q.Append(10)
	q.Append(20)
	q.Append(30)

	got := collectTimes(&q)
	want := []uint32{10, 20, 30}
	if len(got) != len(want) {
		t.Fatalf("got %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("index %d: got %d, want %d", i, got[i], want[i])
		}
	}
}

func TestPurgeTime(t *testing.T) {
	var q OutputQueue
	q.Init(10)

	for _, ts := range []uint32{5, 10, 15, 20, 25} {
		q.Append(ts)
	}
	// now=20, maxAge=10, cutoff=10: timestamps < 10 are removed
	q.PurgeTime(20)

	got := collectTimes(&q)
	want := []uint32{10, 15, 20, 25}
	if len(got) != len(want) {
		t.Fatalf("got %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("index %d: got %d, want %d", i, got[i], want[i])
		}
	}
}

func TestPurgeAll(t *testing.T) {
	var q OutputQueue
	q.Init(5)

	for _, ts := range []uint32{1, 2, 3} {
		q.Append(ts)
	}
	q.PurgeTime(100)

	got := collectTimes(&q)
	if len(got) != 0 {
		t.Fatalf("expected empty queue, got %v", got)
	}
}

func TestGrowBeyondInitialCapacity(t *testing.T) {
	var q OutputQueue
	q.Init(1000)

	const n = 100
	for i := uint32(0); i < n; i++ {
		q.Append(i)
	}

	got := collectTimes(&q)
	if len(got) != n {
		t.Fatalf("got %d items, want %d", len(got), n)
	}
	for i, v := range got {
		if v != uint32(i) {
			t.Errorf("index %d: got %d, want %d", i, v, i)
		}
	}
}

// TestGrowSplit triggers a grow() while the ring buffer is split
// (last < first), which exercises the split-copy branch.
func TestGrowSplit(t *testing.T) {
	var q OutputQueue
	q.Init(1000)

	// Fill to initial capacity (4 slots → 3 usable), then purge the
	// first entries to move q.first forward, creating a split.
	for i := uint32(0); i < 3; i++ {
		q.Append(i)
	}
	// Consume first two entries via PurgeTime so first > 0
	q.data[0] = 0
	q.data[1] = 1
	q.PurgeTime(2) // cutoff=2-1000 wraps; ts<cutoff is false for small ts

	// Force purge manually by adjusting maxAge
	q2 := OutputQueue{}
	q2.Init(0)
	for i := uint32(10); i < 14; i++ { // fills 4-slot ring: 3 usable
		q2.Append(i)
	}
	// q2.first==0, q2.last==3; purge first two to split the buffer
	q2.PurgeTime(12) // cutoff=12, removes 10,11
	// Now first=2, last=3; append two more to force grow while split
	q2.Append(20)
	q2.Append(21) // triggers grow with split buffer

	got := collectTimes(&q2)
	want := []uint32{12, 13, 20, 21}
	if len(got) != len(want) {
		t.Fatalf("got %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("index %d: got %d, want %d", i, got[i], want[i])
		}
	}
}

func TestUint32Wraparound(t *testing.T) {
	var q OutputQueue
	q.Init(10)

	// Timestamps near uint32 max, maxAge=10
	const max = ^uint32(0) // 0xFFFFFFFF
	q.Append(max - 5)
	q.Append(max - 2)
	q.Append(max)
	q.Append(2) // wraps around

	// now = 5, cutoff = 5-10 = 0xFFFFFFFB
	// max-5 = 0xFFFFFFFA < cutoff → purged
	// max-2 and above → kept
	q.PurgeTime(5)

	got := collectTimes(&q)
	want := []uint32{max - 2, max, 2}
	if len(got) != len(want) {
		t.Fatalf("got %v, want %v", got, want)
	}
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("index %d: got %d want %d", i, got[i], want[i])
		}
	}
}

func TestEmptyQueue(t *testing.T) {
	var q OutputQueue
	q.Init(10)

	r := q.Times()
	if !r.Empty() {
		t.Fatal("expected empty range on fresh queue")
	}
	// PurgeTime on empty queue should be a no-op
	q.PurgeTime(100)
}
