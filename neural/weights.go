package neural

import "math"

// GetOutputWeights return the output weights of neuron x,y to neurons on line y.
func (nn *Network) GetOutputWeights(layerID, x, y int) (e2e, e2i, i2e []float64, center int) {
	layer := nn.Layer[layerID]

	minX := math.MaxInt
	maxX := math.MinInt
	neuron := &nn.Neuron[layer.Excitatory[x][y]]
	for _, synapseID := range neuron.Output {
		synapse := nn.Synapse[synapseID]
		target := &nn.Neuron[synapse.Post]
		if int(target.Y) != y {
			continue
		}
		if int(target.X) < minX {
			minX = int(target.X)
		}
		if int(target.X) > maxX {
			maxX = int(target.X)
		}
	}

	neuron = &nn.Neuron[layer.Inhibitory[x][y]]
	for _, synapseID := range neuron.Output {
		synapse := nn.Synapse[synapseID]
		target := &nn.Neuron[synapse.Post]
		if int(target.Y) != y {
			continue
		}
		if int(target.X) < minX {
			minX = int(target.X)
		}
		if int(target.X) > maxX {
			maxX = int(target.X)
		}
	}
	width := maxX - minX + 1
	center = x - minX
	e2e = make([]float64, width)
	e2i = make([]float64, width)
	i2e = make([]float64, width)

	neuron = &nn.Neuron[layer.Excitatory[x][y]]
	for _, synapseID := range neuron.Output {
		synapse := nn.Synapse[synapseID]
		target := &nn.Neuron[synapse.Post]
		if int(target.Y) != y {
			continue
		}
		if target.Inhibitory {
			e2i[int(target.X)-minX] = float64(synapse.Weight)
		} else {
			e2e[int(target.X)-minX] = float64(synapse.Weight)
		}
	}

	neuron = &nn.Neuron[layer.Inhibitory[x][y]]
	for _, synapseID := range neuron.Output {
		synapse := nn.Synapse[synapseID]
		target := &nn.Neuron[synapse.Post]
		if int(target.Y) != y {
			continue
		}
		i2e[int(target.X)-minX] = float64(synapse.Weight)
	}
	return
}
