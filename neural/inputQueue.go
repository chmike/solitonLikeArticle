package neural

// InputQueue is a queue of the input spikes of the neuron.
// Every discrete time, the input synapses are scanned and
// all inputs with a spike are queued in the input queue.
// When modifying the synaptic weight, if the neuron spikes,
// the input queue is scanned and all synapses with an input
// spike are subject to an LTP whose strength decrease with
// the time interval.

// timeDiff returns a negative value then wrapping time a < b.
func timeDiff(a, b uint32) int32 {
	return int32(a - b)
}

// InputQueue holds the incoming spikes.
type InputQueue struct {
	data        []uint32 // growable circular buffer of input spikes
	first, last int      // index of first and after last entry, equal if empty
	header      int      // index to header or -1 if none
	sizeMask    int      // length of data minus 1
	lastTime    uint32   // last time
	maxAge      uint32   // maximum time in input queue
}

// Init initializes the input queue.
func (q *InputQueue) Init(maxAge uint32) {
	q.header = -1
	q.maxAge = maxAge
}

// PurgeTime removes all outdated entries.
func (q *InputQueue) PurgeTime(now uint32) {
	cutoff := now - q.maxAge
	for q.first != q.last {
		ts := q.data[q.first]
		if int32(ts-cutoff) >= 0 {
			return
		}
		counter := q.data[(q.first+1)&q.sizeMask]
		nExc := int(counter & 0xFFFF)
		nInh := int(counter >> 16)
		q.first = (q.first + 2 + nExc + nInh) & q.sizeMask
	}
}

// AppendExcitatory append the excitatory spike with the given time.
func (q *InputQueue) AppendExcitatory(time uint32, id uint32) {
	if time != q.lastTime || q.header == -1 {
		// start a new block of indexes
		q.pushWord(time)
		q.header = q.last
		q.lastTime = time
		q.pushWord(0)
	}
	q.pushWord(id)
	// increment #excitatory synapses in header
	q.data[q.header]++
}

// AppendInhibitory append the inhibitory spike with the given time.
func (q *InputQueue) AppendInhibitory(time uint32, id uint32) {
	if time != q.lastTime || q.header == -1 {
		// start a new block of indexes
		q.pushWord(time)
		q.header = q.last
		q.lastTime = time
		q.pushWord(0)
	}
	q.pushWord(id)
	// increment #inhibitory synapses in header
	q.data[q.header] += 0x10000
}

// pushWord appends word w to the input queue.
func (q *InputQueue) pushWord(w uint32) {
	nextLast := (q.last + 1) & q.sizeMask
	if nextLast == q.first {
		q.grow()
		nextLast = (q.last + 1) & q.sizeMask
	}
	q.data[q.last] = w
	q.last = nextLast
}

// grow extends the storage.
func (q *InputQueue) grow() {
	if q.sizeMask == 0 {
		// queue has no buffer, first call to pushWord and grow
		const initialSize = 32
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
		q.header -= q.first
		q.last = copy(data, q.data[q.first:q.last])
		q.first = 0
		q.data = data
		return
	}
	// data is split
	last := copy(data, q.data[q.first:])
	if q.header >= q.first {
		q.header -= q.first
	} else {
		q.header += last
	}
	q.last = last + copy(data[last:], q.data[:q.last])
	q.first = 0
	q.data = data
}

// BlockRange holds a range of blocks in the queue.
type BlockRange struct {
	q   *InputQueue
	pos int
}

// Times initializes a time block iterator.
func (q *InputQueue) Times() BlockRange {
	return BlockRange{q: q, pos: q.first}
}

// Empty returns true if there are no more blocks.
func (b *BlockRange) Empty() bool {
	return b.q == nil || b.pos == b.q.last
}

// PopFront moves to the next block.
func (b *BlockRange) PopFront() {
	if !b.Empty() {
		size := b.q.data[(b.pos+1)&b.q.sizeMask]
		b.pos = (b.pos + 2 + int(size&0xFFFF) + int(size>>16)) & b.q.sizeMask
	}
}

// Front returns the front most block time.
func (b *BlockRange) Front() uint32 {
	return b.q.data[b.pos]
}

// SynapseRange is a range of synapse indexes.
type SynapseRange struct {
	q        *InputQueue
	pos, end int
}

// Excitatory returns a range of excitatory synapse in the block.
func (b *BlockRange) Excitatory() SynapseRange {
	if b.Empty() {
		return SynapseRange{}
	}
	pos := (b.pos + 1) & b.q.sizeMask
	size := b.q.data[pos]
	pos = (pos + 1) & b.q.sizeMask
	return SynapseRange{
		q:   b.q,
		pos: pos,
		end: (pos + int(size&0xFFFF)) & b.q.sizeMask,
	}
}

// Inhibitory returns a range of inhibitory synapse indexes in the block.
func (b *BlockRange) Inhibitory() SynapseRange {
	if b.Empty() {
		return SynapseRange{}
	}
	pos := (b.pos + 1) & b.q.sizeMask
	size := b.q.data[pos]
	pos = (pos + 1 + int(size&0xFFFF)) & b.q.sizeMask
	return SynapseRange{
		q:   b.q,
		pos: pos,
		end: (pos + int(size>>16)) & b.q.sizeMask,
	}
}

// Empty returns true if the synapse
func (s *SynapseRange) Empty() bool {
	return s.q == nil || s.pos == s.end
}

// PopFront removes the front most synapse index from the range.
func (s *SynapseRange) PopFront() {
	if s.pos != s.end {
		s.pos = (s.pos + 1) & s.q.sizeMask
	}
}

// Front returns the front most synapse index.
func (s *SynapseRange) Front() uint32 {
	return s.q.data[s.pos]
}
