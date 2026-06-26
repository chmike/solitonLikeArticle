package neural

import (
	"testing"
)

// collectBlocks extracts all blocks as a slice of struct{time, exc, inh []int}
type block struct {
	time uint32
	exc  []uint32
	inh  []uint32
}

func collectBlocks(q *InputQueue) []block {
	var result []block
	r := q.Times()
	for !r.Empty() {
		b := block{time: r.Front()}
		exc := r.Excitatory()
		for !exc.Empty() {
			b.exc = append(b.exc, exc.Front())
			exc.PopFront()
		}
		inh := r.Inhibitory()
		for !inh.Empty() {
			b.inh = append(b.inh, inh.Front())
			inh.PopFront()
		}
		result = append(result, b)
		r.PopFront()
	}
	return result
}

func assertBlocks(t *testing.T, got, want []block) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("got %d blocks, want %d\ngot:  %v\nwant: %v", len(got), len(want), got, want)
	}
	for i, w := range want {
		g := got[i]
		if g.time != w.time {
			t.Errorf("block %d: time got %d, want %d", i, g.time, w.time)
		}
		assertIDs(t, "exc", i, g.exc, w.exc)
		assertIDs(t, "inh", i, g.inh, w.inh)
	}
}

func assertIDs(t *testing.T, kind string, blockIdx int, got, want []uint32) {
	t.Helper()
	if len(got) != len(want) {
		t.Errorf("block %d %s: got %v, want %v", blockIdx, kind, got, want)
		return
	}
	for j, w := range want {
		if got[j] != w {
			t.Errorf("block %d %s[%d]: got %d, want %d", blockIdx, kind, j, got[j], w)
		}
	}
}

// --- tests ---

func TestInputQueueEmpty(t *testing.T) {
	var q InputQueue
	q.Init(100)

	r := q.Times()
	if !r.Empty() {
		t.Fatal("expected empty range on fresh queue")
	}
	// PurgeTime on empty queue must be a no-op
	q.PurgeTime(100)
}

func TestInputQueueSingleExcitatory(t *testing.T) {
	var q InputQueue
	q.Init(100)

	q.AppendExcitatory(10, 3)

	got := collectBlocks(&q)
	want := []block{{time: 10, exc: []uint32{3}}}
	assertBlocks(t, got, want)
}

func TestInputQueueSingleInhibitory(t *testing.T) {
	var q InputQueue
	q.Init(100)

	q.AppendInhibitory(10, 7)

	got := collectBlocks(&q)
	want := []block{{time: 10, inh: []uint32{7}}}
	assertBlocks(t, got, want)
}

func TestInputQueueMixedSameTime(t *testing.T) {
	var q InputQueue
	q.Init(100)

	q.AppendExcitatory(5, 1)
	q.AppendExcitatory(5, 2)
	q.AppendInhibitory(5, 10)
	q.AppendInhibitory(5, 11)

	got := collectBlocks(&q)
	want := []block{{time: 5, exc: []uint32{1, 2}, inh: []uint32{10, 11}}}
	assertBlocks(t, got, want)
}

func TestInputQueueMultipleBlocks(t *testing.T) {
	var q InputQueue
	q.Init(100)

	q.AppendExcitatory(10, 1)
	q.AppendInhibitory(10, 5)
	q.AppendExcitatory(20, 2)
	q.AppendExcitatory(20, 3)
	q.AppendInhibitory(30, 9)

	got := collectBlocks(&q)
	want := []block{
		{time: 10, exc: []uint32{1}, inh: []uint32{5}},
		{time: 20, exc: []uint32{2, 3}},
		{time: 30, inh: []uint32{9}},
	}
	assertBlocks(t, got, want)
}

func TestInputQueuePurgePartial(t *testing.T) {
	var q InputQueue
	q.Init(10)

	q.AppendExcitatory(5, 1)
	q.AppendExcitatory(10, 2)
	q.AppendExcitatory(15, 3)
	q.AppendExcitatory(20, 4)

	// cutoff = 20-10 = 10 → block at t=5 removed, t=10 kept
	q.PurgeTime(20)

	got := collectBlocks(&q)
	want := []block{
		{time: 10, exc: []uint32{2}},
		{time: 15, exc: []uint32{3}},
		{time: 20, exc: []uint32{4}},
	}
	assertBlocks(t, got, want)
}

func TestInputQueuePurgeAll(t *testing.T) {
	var q InputQueue
	q.Init(5)

	q.AppendExcitatory(1, 0)
	q.AppendExcitatory(2, 1)
	q.AppendExcitatory(3, 2)

	q.PurgeTime(100)

	got := collectBlocks(&q)
	if len(got) != 0 {
		t.Fatalf("expected empty queue, got %v", got)
	}
}

func TestInputQueueGrow(t *testing.T) {
	var q InputQueue
	q.Init(10000)

	// Push enough spikes to force multiple grows (initial size = 32)
	const nTimes = 50
	const nSynapses = 10
	for t := uint32(0); t < nTimes; t++ {
		for s := uint32(0); s < nSynapses; s++ {
			q.AppendExcitatory(t, s)
		}
	}

	got := collectBlocks(&q)
	if len(got) != nTimes {
		t.Fatalf("got %d blocks, want %d", len(got), nTimes)
	}
	for i, b := range got {
		if b.time != uint32(i) {
			t.Errorf("block %d: time got %d, want %d", i, b.time, i)
		}
		if len(b.exc) != nSynapses {
			t.Errorf("block %d: got %d exc synapses, want %d", i, len(b.exc), nSynapses)
		}
		for j, id := range b.exc {
			if id != uint32(j) {
				t.Errorf("block %d exc[%d]: got %d, want %d", i, j, id, j)
			}
		}
	}
}

// TestInputQueueGrowSplit forces a grow() while the ring buffer is split
// (last < first) and the header straddles the wrap boundary.
func TestInputQueueGrowSplit(t *testing.T) {
	var q InputQueue
	q.Init(10000)

	// Step 1: fill the initial buffer (32 slots).
	// Each block uses 3 words (timestamp + header + 1 id).
	// 32 slots / 3 words = 10 blocks max before grow.
	// Append 8 blocks to stay just under capacity.
	for i := uint32(0); i < 8; i++ {
		q.AppendExcitatory(uint32(i), i)
	}

	// Step 2: purge first 4 blocks to advance q.first.
	// Each block = 3 words, so q.first advances by 12.
	q.maxAge = 4
	q.PurgeTime(8) // cutoff=4, removes t=0..3

	// Step 3: append enough blocks to wrap q.last past 0
	// and then trigger a grow while the buffer is split.
	for i := uint32(8); i < 40; i++ {
		q.AppendExcitatory(uint32(i), i)
	}

	got := collectBlocks(&q)
	// Expect blocks for t=4..39 = 36 blocks
	if len(got) != 36 {
		t.Fatalf("got %d blocks, want 36", len(got))
	}
	for i, b := range got {
		wantTime := uint32(i + 4)
		if b.time != wantTime {
			t.Errorf("block %d: time got %d, want %d", i, b.time, wantTime)
		}
		wantID := uint32(i + 4)
		if len(b.exc) != 1 || b.exc[0] != wantID {
			t.Errorf("block %d: exc got %v, want [%d]", i, b.exc, wantID)
		}
	}
}

func TestInputQueueUint32Wraparound(t *testing.T) {
	var q InputQueue
	q.Init(10)

	const max = ^uint32(0)
	q.AppendExcitatory(max-5, 1)
	q.AppendExcitatory(max-2, 2)
	q.AppendExcitatory(max, 3)
	q.AppendExcitatory(2, 4) // wraps around

	// cutoff = 5 - 10 = max-4; block at max-5 is removed
	q.PurgeTime(5)

	got := collectBlocks(&q)
	want := []block{
		{time: max - 2, exc: []uint32{2}},
		{time: max, exc: []uint32{3}},
		{time: 2, exc: []uint32{4}},
	}
	assertBlocks(t, got, want)
}

func TestInputQueueHeaderUpdate(t *testing.T) {
	// Verify that appending to the same timestamp merges into one block,
	// while a new timestamp creates a new block.
	var q InputQueue
	q.Init(100)

	q.AppendExcitatory(42, 0)
	q.AppendExcitatory(42, 1) // same time → same block
	q.AppendInhibitory(42, 5) // still same time
	q.AppendExcitatory(43, 2) // new time → new block

	got := collectBlocks(&q)
	want := []block{
		{time: 42, exc: []uint32{0, 1}, inh: []uint32{5}},
		{time: 43, exc: []uint32{2}},
	}
	assertBlocks(t, got, want)
}
