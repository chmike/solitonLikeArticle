package neural

// OutputQueue is a queue of spiking events produced by the neuron.
type OutputQueue struct {
	data        []uint32
	first, last int
	sizeMask    int
	maxAge      uint32
}

// Init initializes the output queue.
func (q *OutputQueue) Init(maxAge uint32) {
	q.maxAge = maxAge
}

// PurgeTime removes all outdated entries.
func (q *OutputQueue) PurgeTime(now uint32) {
	cutoff := now - q.maxAge
	for q.first != q.last {
		ts := q.data[q.first]
		if int32(ts-cutoff) >= 0 {
			return
		}
		q.first = (q.first + 1) & q.sizeMask
	}
}

// Append adds time to the queue.
func (q *OutputQueue) Append(time uint32) {
	nextLast := (q.last + 1) & q.sizeMask
	if nextLast == q.first {
		q.grow()
		nextLast = (q.last + 1) & q.sizeMask
	}
	q.data[q.last] = time
	q.last = nextLast
}

// grow extends the storage.
func (q *OutputQueue) grow() {
	if q.sizeMask == 0 {
		// queue has no buffer, first call to grow
		const initialSize = 4
		q.data = make([]uint32, initialSize)
		q.sizeMask = initialSize - 1
		// assert q.first and q.last are 0
		return
	}
	// allocate new buffer
	data := make([]uint32, len(q.data)*2)
	q.sizeMask = len(data) - 1
	// if data is unsplit
	if q.last > q.first {
		q.last = copy(data, q.data[q.first:q.last])
		q.first = 0
		q.data = data
		return
	}
	// data is split
	last := copy(data, q.data[q.first:])
	q.last = last + copy(data[last:], q.data[:q.last])
	q.first = 0
	q.data = data
}

// TimeRange is a range of time values.
type TimeRange struct {
	q        *OutputQueue
	pos, end int
}

// Times returns a time range.
func (q *OutputQueue) Times() TimeRange {
	return TimeRange{q: q, pos: q.first, end: q.last}
}

// Empty returns true when the range is empty.
func (t *TimeRange) Empty() bool {
	return t.pos == t.end
}

// PopRange removes the front most item.
func (t *TimeRange) PopFront() {
	if !t.Empty() {
		t.pos = (t.pos + 1) & t.q.sizeMask
	}
}

// Front returns the front most time of the range.
func (t *TimeRange) Front() uint32 {
	return t.q.data[t.pos]
}
