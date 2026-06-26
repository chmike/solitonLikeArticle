package neural

import "fmt"

func (nn *Network) Check() error {
	if len(nn.Spikes) != len(nn.Neuron) {
		return fmt.Errorf("check: expect %d Spikes, got %d", len(nn.Neuron), len(nn.Spikes))
	}
	if len(nn.nextSpikes) != len(nn.Neuron) {
		return fmt.Errorf("check: expect %d nextSpikes, got %d", len(nn.Neuron), len(nn.nextSpikes))
	}

	for layerID := range nn.Layer {
		if err := nn.checkLayer(uint16(layerID)); err != nil {
			return fmt.Errorf("check: %w", err)
		}
	}
	return nil
}

func (nn *Network) checkLayer(layerID uint16) error {
	layer := &nn.Layer[layerID]
	for x := range layer.XDim {
		for y := range layer.YDim {
			eID := layer.Excitatory[x][y]
			iID := layer.Inhibitory[x][y]
			if nn.Neuron[eID].Inhibitory {
				return fmt.Errorf("layer %d: excitatory neuron %d is inhibitory", layerID, eID)
			}
			if !nn.Neuron[iID].Inhibitory {
				return fmt.Errorf("layer %d: inhibitory neuron %d is excitatory", layerID, eID)
			}
		}
	}
	return nil
}

func (nn *Network) checkNeurons() error {
	for neuronID := range nn.Neuron {
		neuron := &nn.Neuron[neuronID]
		for _, synapseID := range neuron.ExcInput {
			synapse := &nn.Synapse[synapseID]
			if int(synapse.Post) != neuronID {
				return fmt.Errorf("synapse %d: expect post synapse %d, got %d", synapseID, neuronID, synapse.Post)
			}
			if nn.Neuron[synapse.Pre].Inhibitory {
				return fmt.Errorf("synapse %d: expect pre excitatory, got inhibitory", synapseID)
			}
		}
		for _, synapseID := range neuron.InhInput {
			synapse := &nn.Synapse[synapseID]
			if int(synapse.Post) != neuronID {
				return fmt.Errorf("synapse %d: expect post synapse %d, got %d", synapseID, neuronID, synapse.Post)
			}
			if !nn.Neuron[synapse.Pre].Inhibitory {
				return fmt.Errorf("synapse %d: expect pre inhibitory, got excitatory", synapseID)
			}
		}
	}
	return nil
}
