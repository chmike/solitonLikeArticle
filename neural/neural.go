package neural

import (
	"fmt"
	"math"
	"sync"
)

type Neuron struct {
	Output       []uint32    // index of output synapses
	ExcInput     []uint32    // index of excitatory input synapses
	InhInput     []uint32    // index of inhibitory input synapses
	inputSpikes  InputQueue  // queue of input spikes
	outputSpikes OutputQueue // queue of output spikes
	Threshold    float32     // neuron threshold
	sumW         float32     // sum of synaptic weights
	Layer        uint16      // layer index
	X, Y         uint16      // 2D coordinate in layer
	Inhibitory   bool        // true when neuron is inhibitory
}

type Synapse struct {
	Weight    float32
	Pre, Post uint32
}

// WSTDPParams are the parameters for the synaptic weight update.
type WSTDPParams struct {
	LTPA, LTPB, LTDA, LTDB, Eta float32 // WSTDP parameters
}

// NetworkParams.
type NetworkParams struct {
	WSTDP     WSTDPParams     // Synaptic weight update parameters
	Threshold ThresholdParams // Threshold update parameters
	MaxAge    uint32          // maximum age in input or output queue (>0)
}

// DefaultParams returns default parameters.
func DefaultParams() NetworkParams {
	return NetworkParams{
		MaxAge: 3,
		WSTDP: WSTDPParams{
			LTPA: 2.,
			LTPB: 2e-4,
			LTDA: 1e-3,
			LTDB: 1,
			Eta:  0.005,
		},
		Threshold: ThresholdParams{
			Active:  0.01,
			Minimum: 0.10,
			Maximum: 0.60,
			Eta:     0.1,
			Epsilon: 0.1,
		},
	}
}

// ThresholdParams parameters.
type ThresholdParams struct {
	Active  float32 // activity threshold
	Minimum float32 // minimum threshold value
	Maximum float32 // maximum threshold value
	Eta     float32 // eta for threshold update
	Epsilon float32 // smallest value for threshold delta t factor
}

// Layer is a neural network layer.
type Layer struct {
	Name       string
	XDim, YDim uint16
	Excitatory [][]uint32 // excitatory neurons by x,y coordinate
	Inhibitory [][]uint32 // inhibitory neurons by x,y coordinate
}

// Network is a collection of neurons, synapses and layers.
// It executes the simulation steps.
type Network struct {
	Neuron          []Neuron      // network neurons
	Synapse         []Synapse     // network synapses
	Layer           []Layer       // network layers
	Spikes          []float32     // current neuron spiking state (0 silent, 1 spiking)
	nextSpikes      []float32     // next neuron spiking state (0 silent, 1 spiking)
	Params          NetworkParams // network parameters
	Time            uint32        // current time
	FrozenSynapse   bool          // true when the synaptic weights are frozen
	FrozenThreshold bool          // true when the thresholds are frozen
	deltaTFactor    []float32     // delta time threshold factors
}

// Init initializes the network with the given parameters, and sets the time to 0.
func (nn *Network) Init(params NetworkParams) {
	nn.Params = params
	nn.Time = 0
	nn.Neuron = nn.Neuron[:0]
	nn.Synapse = nn.Synapse[:0]
	nn.Layer = nn.Layer[:0]
	nn.Spikes = nn.Spikes[:0]
	nn.nextSpikes = nn.nextSpikes[:0]
	nn.FrozenSynapse = false
	nn.FrozenThreshold = false
	nn.deltaTFactor = newDeltaTFactor(params.Threshold.Eta, params.Threshold.Epsilon, int(params.MaxAge))
}

// New returns a new empty network.
func New(params NetworkParams) *Network {
	nn := &Network{}
	nn.Init(params)
	return nn
}

// AddLayer adds a layer and returns its layerID.
func (nn *Network) AddLayer(name string, xDim, yDim int) uint16 {
	layerID := uint16(len(nn.Layer))
	nn.Layer = append(nn.Layer, Layer{
		Name:       name,
		XDim:       uint16(xDim),
		YDim:       uint16(yDim),
		Excitatory: make([][]uint32, xDim),
		Inhibitory: make([][]uint32, xDim),
	})
	layer := &nn.Layer[layerID]
	for i := range xDim {
		layer.Excitatory[i] = make([]uint32, yDim)
		layer.Inhibitory[i] = make([]uint32, yDim)
	}
	return layerID
}

// AddExcitatoryNeuron adds an excitatory neuron to the given layer with coordinates x, y
// and the given initial threshold. Returns the neuronID.
func (nn *Network) AddExcitatoryNeuron(layerID, x, y uint16, threshold float32) uint32 {
	neuronID := uint32(len(nn.Neuron))
	nn.Neuron = append(nn.Neuron, Neuron{
		Threshold: threshold,
		Layer:     layerID,
		X:         x,
		Y:         y,
	})
	neuron := &nn.Neuron[neuronID]
	neuron.inputSpikes.Init(nn.Params.MaxAge)
	neuron.outputSpikes.Init(nn.Params.MaxAge)
	nn.Layer[layerID].Excitatory[x][y] = neuronID
	nn.Spikes = append(nn.Spikes, 0.)
	nn.nextSpikes = append(nn.nextSpikes, 0.)
	return neuronID
}

// AddInhibitoryNeuron adds an inhibitory neuron to the given layer with coordinates x, y
// and the given initial threshold. Returns the neuronID.
func (nn *Network) AddInhibitoryNeuron(layerID, x, y uint16, threshold float32) uint32 {
	neuronID := uint32(len(nn.Neuron))
	nn.Neuron = append(nn.Neuron, Neuron{
		Threshold:  threshold,
		Layer:      layerID,
		X:          x,
		Y:          y,
		Inhibitory: true,
	})
	neuron := &nn.Neuron[neuronID]
	neuron.inputSpikes.Init(nn.Params.MaxAge)
	neuron.outputSpikes.Init(nn.Params.MaxAge)
	nn.Layer[layerID].Inhibitory[x][y] = neuronID
	nn.Spikes = append(nn.Spikes, 0.)
	nn.nextSpikes = append(nn.nextSpikes, 0.)
	return neuronID
}

// AddSynapse adds a synapse between the neurons pre and post with initial weight w.
func (nn *Network) AddSynapse(preID, postID uint32, w float32) {
	synapseID := uint32(len(nn.Synapse))
	if int(preID) >= len(nn.Neuron) {
		panic("invalid presynaptic neurone ID")
	}
	if int(postID) >= len(nn.Neuron) {
		panic("invalid postsynaptic neurone ID")
	}
	nn.Synapse = append(nn.Synapse, Synapse{Weight: w, Pre: preID, Post: postID})
	nPre := &nn.Neuron[preID]
	nPost := &nn.Neuron[postID]
	nPre.Output = append(nPre.Output, synapseID)
	if nPre.Inhibitory {
		nPost.InhInput = append(nPost.InhInput, synapseID)
		//nPost.sumW += w
	} else {
		nPost.ExcInput = append(nPost.ExcInput, synapseID)
		nPost.sumW += w
	}
}

// Spike returns true if the neuron is forced to spike, and false if in its
// refractory period.
func (nn *Network) Spike(neuronID uint32) bool {
	if nn.Spikes[neuronID] != 0 {
		return false
	}
	nn.Spikes[neuronID] = 1.
	return true
}

// integrateFireAndUpdateSynapticWeights computes and updates the neuron state.
func (nn *Network) integrateFireAndUpdateSynapticWeights(neuronID uint32) {
	neuron := &nn.Neuron[neuronID]

	// integrate
	var sumWx float32
	for _, synapseID := range neuron.ExcInput {
		synapse := &nn.Synapse[synapseID]
		sumWx += synapse.Weight * nn.Spikes[synapse.Pre]
	}
	for _, synapseID := range neuron.InhInput {
		synapse := &nn.Synapse[synapseID]
		sumWx -= synapse.Weight * nn.Spikes[synapse.Pre]
	}

	if neuron.sumW < 0 {
		panic("sumW < 0 !")
	}
	if neuron.Threshold < 0 {
		panic("threshold < 0 !")
	}

	// determine if the neuron is spiking
	var spiking float32
	if sumWx > neuron.Threshold*neuron.sumW && nn.Spikes[neuronID] == 0 {
		spiking = 1.
	}
	nn.nextSpikes[neuronID] = spiking

	// update threshold when threshold is not frozen
	tp := &nn.Params.Threshold
	threshold := neuron.Threshold
	if !nn.FrozenThreshold && sumWx > tp.Active*neuron.sumW {
		neuron.Threshold += tp.Eta * (tp.Minimum - threshold + spiking*(tp.Maximum-threshold))
	}

	// update synaptic weights if weights are not frozen
	if nn.FrozenSynapse {
		return
	}
	// purge queues
	neuron.inputSpikes.PurgeTime(nn.Time)
	neuron.outputSpikes.PurgeTime(nn.Time)

	// queue input spikes
	for _, synapseID := range neuron.ExcInput {
		synapse := &nn.Synapse[synapseID]
		if nn.Spikes[synapse.Pre] != 0 {
			neuron.inputSpikes.AppendExcitatory(nn.Time, synapseID)
			// apply excitatory LTD
			for r := neuron.outputSpikes.Times(); !r.Empty(); r.PopFront() {
				// align LTD window with LTP
				deltaTFactor := nn.deltaTFactor[timeDiff(nn.Time, r.Front())]
				deltaW := deltaTFactor * (nn.Params.WSTDP.LTDA - nn.Params.WSTDP.LTDB*synapse.Weight)
				synapse.Weight += deltaW
				neuron.sumW += deltaW
			}
		}
	}
	for _, synapseID := range neuron.InhInput {
		synapse := &nn.Synapse[synapseID]
		if nn.Spikes[synapse.Pre] != 0 {
			neuron.inputSpikes.AppendInhibitory(nn.Time, synapseID)
			// apply inhibitory LTP (inverted rule for I->E synapses)
			for r := neuron.outputSpikes.Times(); !r.Empty(); r.PopFront() {
				deltaTFactor := nn.deltaTFactor[timeDiff(nn.Time, r.Front())]
				deltaW := deltaTFactor * (nn.Params.WSTDP.LTPA - nn.Params.WSTDP.LTPB*synapse.Weight)
				synapse.Weight += deltaW
				//neuron.sumW += deltaW
			}
		}
	}

	if spiking != 0 {
		neuron.outputSpikes.Append(nn.Time)
		// apply LTP
		for b := neuron.inputSpikes.Times(); !b.Empty(); b.PopFront() {
			deltaTFactor := nn.deltaTFactor[timeDiff(nn.Time, b.Front())]
			for s := b.Excitatory(); !s.Empty(); s.PopFront() {
				synapse := &nn.Synapse[s.Front()]
				deltaW := deltaTFactor * (nn.Params.WSTDP.LTPA - nn.Params.WSTDP.LTPB*synapse.Weight)
				synapse.Weight += deltaW
				neuron.sumW += deltaW
			}
			for s := b.Inhibitory(); !s.Empty(); s.PopFront() {
				synapse := &nn.Synapse[s.Front()]
				// apply inhibitory LTD (inverted rule for I->E synapses)
				deltaW := deltaTFactor * (nn.Params.WSTDP.LTDA - nn.Params.WSTDP.LTDB*synapse.Weight)
				synapse.Weight += deltaW
				//neuron.sumW += deltaW
			}
		}
	}
}

// newDeltaTFactor returns the deltaT factors.
func newDeltaTFactor(eta, epsilon float32, maxAge int) []float32 {
	maxAge++
	deltaTFactor := make([]float32, maxAge)
	deltaTFactor[0] = eta
	ratio := float32(math.Pow(float64(epsilon), 1.0/float64(maxAge-1)))
	for i := 1; i < maxAge; i++ {
		deltaTFactor[i] = deltaTFactor[i-1] * ratio
	}
	return deltaTFactor
}

func (nn *Network) Run(iters, nWorkers int, fSync func(iter int, nn *Network), fAsync func(iter int, nn *Network)) {
	if iters == 0 {
		return
	}
	nWorkers = max(1, nWorkers)
	nWorkers = min(len(nn.Neuron), nWorkers)
	totGoRoutines := nWorkers
	if fAsync != nil {
		totGoRoutines++
	}

	var mtx sync.Mutex
	syncCond := sync.NewCond(&mtx)
	aSyncCond := sync.NewCond(&mtx)

	var iter, cycle, jobDone int
	var allDone, allStarted sync.WaitGroup
	var done bool

	// define the start worker function.
	startWorker := func(f func()) {
		allDone.Go(func() {
			mtx.Lock()
			myCycle := cycle
			allStarted.Done()
			for {
				// wait as long as we are in the same cycle and we are not done
				for myCycle == cycle && !done {
					//println("aSync wait")
					aSyncCond.Wait()
				}
				// if we are done, end loop
				if done {
					break
				}
				// we are now running for this cycle
				myCycle = cycle
				//fmt.Printf("aSync: iter=%d cycle=%d jobDone=%d\n", iter, cycle, jobDone)
				mtx.Unlock()

				// do the job
				f()

				mtx.Lock()
				// the last job to finish notifies the synchronous task
				if jobDone++; jobDone == totGoRoutines {
					//println("broadcast to syncCond")
					syncCond.Broadcast()
				}
			}
			mtx.Unlock()
		})
	}
	allStarted.Add(totGoRoutines)

	// start asynchronous function to be executed in parallel with workers
	if fAsync != nil {
		startWorker(func() { fAsync(iter, nn) })
	}
	// start worker function processing neurons
	for offset := range nWorkers {
		offset := offset
		startWorker(func() {
			for neuronID := offset; neuronID < len(nn.Neuron); neuronID += nWorkers {
				nn.integrateFireAndUpdateSynapticWeights(uint32(neuronID))
			}
		})
	}

	// iterate over the simulations
	allStarted.Wait()
	mtx.Lock()
	for iter = range iters {
		//fmt.Printf("sync: iter=%d cycle=%d jobDone=%d\n", iter, cycle, jobDone)
		// synchronous task swaps Spikes and nextSpikes
		nn.Spikes, nn.nextSpikes = nn.nextSpikes, nn.Spikes
		nn.Time++
		// perform the user provided synchronous task
		fSync(iter, nn)

		jobDone = 0
		cycle++
		//println("broadcast to aSyncCond")
		aSyncCond.Broadcast()
		// wait for all workers to finish this cycle
		for jobDone < totGoRoutines {
			//println("sync wait")
			syncCond.Wait()
		}
	}
	done = true
	aSyncCond.Broadcast()
	mtx.Unlock()
	allDone.Wait()
}

// FillLayer fills the layer with a recursive neural network using the given excitatory
// and inhibitory radius.
func (nn *Network) FillLayer(layerID uint16, EERadius, EIRadius, IERadius int, threshold, wExcInit, wInhInit float32) {
	layer := &nn.Layer[layerID]

	for x := range layer.XDim {
		for y := range layer.YDim {
			nn.AddExcitatoryNeuron(layerID, x, y, threshold)
			nn.AddInhibitoryNeuron(layerID, x, y, threshold)
		}
	}

	type dxdy struct {
		dx, dy int32
	}
	xDim, yDim := int32(layer.XDim), int32(layer.YDim)

	// precompute the E->E synapse offset table
	zone := make([]dxdy, 0, (2*EERadius+1)*(2*EERadius+1))
	r2 := EERadius * EERadius
	for x := -EERadius; x <= EERadius; x++ {
		x2 := x * x
		for y := -EERadius; y <= EERadius; y++ {
			if x2+y*y <= r2 {
				zone = append(zone, dxdy{int32(x), int32(y)})
			}
		}
	}

	// create all the E->E synapses
	for x := range xDim {
		for y := range yDim {
			for _, v := range zone {
				tx := x + v.dx
				ty := y + v.dy
				if tx < 0 || tx >= xDim || ty < 0 || ty >= yDim {
					continue
				}
				nn.AddSynapse(layer.Excitatory[x][y], layer.Excitatory[tx][ty], wExcInit)
			}
		}
	}

	// precompute the E->I synapse offset table
	zone = zone[:0]
	r2 = EIRadius * EIRadius
	for x := -EIRadius; x <= EIRadius; x++ {
		x2 := x * x
		for y := -EIRadius; y <= EIRadius; y++ {
			if x2+y*y <= r2 {
				zone = append(zone, dxdy{int32(x), int32(y)})
			}
		}
	}

	// create all the E->I synapses
	for x := range xDim {
		for y := range yDim {
			for _, v := range zone {
				tx := x + v.dx
				ty := y + v.dy
				if tx < 0 || tx >= xDim || ty < 0 || ty >= yDim {
					continue
				}
				nn.AddSynapse(layer.Excitatory[x][y], layer.Inhibitory[tx][ty], wExcInit)
			}
		}
	}

	// precompute the I->E synapse offset table
	zone = zone[:0]
	r2 = IERadius * IERadius
	for x := -IERadius; x <= IERadius; x++ {
		x2 := x * x
		for y := -IERadius; y <= IERadius; y++ {
			if x2+y*y <= r2 {
				zone = append(zone, dxdy{int32(x), int32(y)})
			}
		}
	}

	// create all the I->E synapses
	for x := range xDim {
		for y := range yDim {
			for _, v := range zone {
				tx := x + v.dx
				ty := y + v.dy
				if tx < 0 || tx >= xDim || ty < 0 || ty >= yDim {
					continue
				}
				nn.AddSynapse(layer.Inhibitory[x][y], layer.Excitatory[tx][ty], wInhInit)
			}
		}
	}
}

// MakeStimulatingZone returns the list of excitatory neurons to be forced to spike.
func (nn *Network) MakeStimulationZone(layerID uint16, x, y, radius int) []uint32 {
	if int(layerID) >= len(nn.Layer) {
		panic(fmt.Sprintf("MakeStimulationZone: layerID %d out of range", layerID))
	}
	layer := &nn.Layer[layerID]
	xDim := int(layer.XDim)
	yDim := int(layer.YDim)
	if radius < 0 {
		panic(fmt.Sprintf("MakeStimulationZone: radius %d is invalid", radius))
	}
	neurons := make([]uint32, 0, (2*radius+1)*(2*radius+1))
	r2 := radius * radius
	for dx := -radius; dx <= radius; dx++ {
		dx2 := dx * dx
		for dy := -radius; dy <= radius; dy++ {
			if dx2+dy*dy > r2 {
				continue
			}
			tx, ty := x+dx, y+dy
			if tx < 0 || ty < 0 || tx >= xDim || ty >= yDim {
				continue
			}
			neurons = append(neurons, layer.Excitatory[tx][ty])
		}
	}
	return neurons
}

// Stimulate make all the neurons in the zone spike.
func (nn *Network) Stimulate(zone []uint32) {
	for _, v := range zone {
		nn.Spike(v)
	}
}

// SumExcW returns the sum of excitatory synapse's weight.
func (n *Neuron) SumExcW() float32 {
	return n.sumW
}
