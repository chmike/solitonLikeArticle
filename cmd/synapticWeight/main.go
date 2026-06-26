package main

import (
	"fmt"
	"log"
	"map2Dstudy/neural"
	"os"
	"path/filepath"

	"github.com/chmike/plots"
	"gonum.org/v1/plot/plotter"
	"gonum.org/v1/plot/vg"
)

func main() {
	const (
		iters         = 20   // number of iterations
		nWorkers      = 1    // number of concurrent worker go routines
		threshold     = 0.10 // 0.15
		width         = 200  // excitatory neuron width (must be even)
		height        = 100  // excitatory neuron width
		inhPercent    = 100  // percentage of inhibitory neurons relative to excitatory
		EERadius      = 9
		IERadius      = 5
		EIRadius      = 5
		excWeight     = .5
		inhWeight     = 3 // 10
		threshActive  = 0.01
		threshMinimum = 0.05
		threshMaximum = 0.50
		threshEta     = 0.01
		stimPeriod    = 7
		stimRadius    = 4     // 3
		stimEnd       = iters //- 50
		wstdpMaxAge   = stimPeriod + 1
		wstdpLTPA     = 2
		wstdpLTPB     = 1e-4
		wstdpLTDA     = 1e-3
		wstdpLTDB     = 1
		wstdpEta      = 0.005
		wstdpEpsilon  = 0.1
	)

	// const (
	// 	width      = 200 // must be even
	// 	height     = 100
	// 	iters      = 20
	// 	nWorkers   = 20
	// 	EERadius   = 9
	// 	EIRadius   = 5
	// 	IERadius   = 5
	// 	threshold  = .15
	// 	wExcInit   = .5
	// 	wInhInit   = 10.
	// 	stimX      = width / 2
	// 	stimY      = height / 2
	// 	stimRadius = 3
	// 	stimPeriod = 7
	// )

	params := neural.DefaultParams()
	params.MaxAge = stimPeriod
	params.Threshold.Active = threshActive
	params.Threshold.Minimum = threshMinimum
	params.Threshold.Maximum = threshMaximum
	params.Threshold.Eta = threshEta
	params.Threshold.Epsilon = wstdpEpsilon
	params.WSTDP.LTPA = wstdpLTPA
	params.WSTDP.LTPB = wstdpLTPB
	params.WSTDP.LTDA = wstdpLTDA
	params.WSTDP.LTDB = wstdpLTDB
	params.WSTDP.Eta = wstdpEta

	nn := neural.New(params)

	layerID := nn.AddLayer("map", width, height)
	nn.FillLayer(layerID, EERadius, EIRadius, IERadius, threshold, excWeight, inhWeight)

	stimZone := nn.MakeStimulationZone(layerID, width/2, height/2, stimRadius)

	if err := nn.Check(); err != nil {
		log.Fatal(err)
	}

	// pick neuron and synapse to monitor
	x, y := 3*width/4, height/2
	x2, y2 := x+3, y

	srcExcNeuronID := nn.Layer[layerID].Excitatory[x][y]
	dstExcNeuronID := nn.Layer[layerID].Excitatory[x2][y2]
	srcInhNeuronID := nn.Layer[layerID].Inhibitory[x][y]
	dstInhNeuronID := nn.Layer[layerID].Inhibitory[x2][y2]

	var eeSynID, eiSynID, ieSynID int

	neuron := &nn.Neuron[dstExcNeuronID]
	for _, synapseID := range neuron.ExcInput {
		synapse := &nn.Synapse[synapseID]
		if synapse.Pre == srcExcNeuronID {
			eeSynID = int(synapseID)
			break
		}
	}

	for _, synapseID := range neuron.InhInput {
		synapse := &nn.Synapse[synapseID]
		if synapse.Pre == srcInhNeuronID {
			ieSynID = int(synapseID)
			break
		}
	}
	neuron = &nn.Neuron[dstInhNeuronID]
	for _, synapseID := range neuron.ExcInput {
		synapse := &nn.Synapse[synapseID]
		if synapse.Pre == srcExcNeuronID {
			eiSynID = int(synapseID)
			break
		}
	}

	os.Mkdir("data", 0777)
	csvFile, err := os.Create(filepath.Join("data", "synapticWeightEvolution.csv"))
	dumpFile, err := os.Create(filepath.Join("data", "dump.txt"))

	fmt.Fprintln(csvFile, "t, ee, ei, ie: ")
	var eePts, eiPts, iePts plotter.XYs

	// perform the simulation
	step := iters * 10 / 100
	nn.Run(iters, nWorkers,
		// synchronous operation
		func(iter int, nn *neural.Network) {
			// stimulate periodically
			if iter%stimPeriod == 0 && iter < iters*90/100 {
				nn.Stimulate(stimZone)
			}
			if iter%step == 0 {
				fmt.Printf("%d %%\n", iter*10/step)
			}

			DumpEE(dumpFile, iter, nn)

			eePts = append(eePts, plotter.XY{X: float64(iter), Y: float64(nn.Synapse[eeSynID].Weight)})
			eiPts = append(eiPts, plotter.XY{X: float64(iter), Y: float64(nn.Synapse[eiSynID].Weight)})
			iePts = append(iePts, plotter.XY{X: float64(iter), Y: float64(nn.Synapse[ieSynID].Weight)})
			fmt.Fprintf(csvFile, "%d,%f,%f,%f\n", iter, nn.Synapse[eeSynID].Weight, nn.Synapse[eiSynID].Weight, nn.Synapse[ieSynID].Weight)
		},
		nil)

	csvFile.Close()
	plotLines := plots.Lines{
		Title:  "Single neuron weights",
		XLabel: "Time",
		GridX:  true,
		XDim:   30 * vg.Centimeter,
		Lines: []plots.Line{
			{
				Label:  "ee",
				Points: eePts,
				Color:  plots.DarkColors.Id(1),
			},
			{
				Label:  "ei",
				Points: eiPts,
				Color:  plots.DarkColors.Id(2),
			},
			{
				Label:  "ie",
				Points: iePts,
				Color:  plots.DarkColors.Id(3),
			},
		},
	}
	os.Mkdir("images", 0777)
	if err := plots.MakeLinePlot(plotLines, filepath.Join("images", "map2DWeights.svg")); err != nil {
		log.Fatal(err)
	}

	e2e, e2i, i2e, center := nn.GetOutputWeights(int(layerID), x, y)
	os.Mkdir("data", 0777)
	file, err := os.Create(filepath.Join("data", "outputWeight.csv"))
	if err != nil {
		log.Fatal(err)
	}
	fmt.Fprintln(file, "x, ee, ei, ie")
	for i := range e2e {
		fmt.Fprintf(file, "%d,%4f,%4f,%4f\n", x+i-center, e2e[i], e2i[i], i2e[i])
	}
	file.Close()

	layer := &nn.Layer[layerID]
	file, err = os.Create(filepath.Join("data", "thresholds.csv"))
	if err != nil {
		log.Fatal(err)
	}
	fmt.Fprintln(file, "x, y, excThresh, inhThresh")
	for i := range width {
		fmt.Fprintf(file, "%d,%d,%.4f,%.4f\n", i, y,
			nn.Neuron[layer.Excitatory[i][y]].Threshold,
			nn.Neuron[layer.Inhibitory[i][y]].Threshold)
	}
	file.Close()
}

func DumpEE(f *os.File, iter int, net *neural.Network) {
	l0 := net.Layer[0]
	y := uint32(len(l0.Excitatory[0]) / 2)
	for x := range uint32(len(l0.Excitatory)) {
		postID := l0.Excitatory[x][y]
		neuron := &net.Neuron[postID]
		fmt.Fprintf(f, "S=%d N=(%d,%d) thr=%f sumW=%f spike=%v\n",
			iter, x, y, neuron.Threshold, neuron.SumExcW(), net.Spikes[postID] == 1.)
		for _, i := range neuron.ExcInput {
			syn := &net.Synapse[i]
			neuronPre := &net.Neuron[syn.Pre]
			preX, preY := uint32(neuronPre.X), uint32(neuronPre.Y)
			if preY == y && preX >= x-5 && preX < x {
				fmt.Fprintf(f, "S=%d E=(%d,%d)->(%d,%d) w=%f\n",
					iter, preX, preY, x, y, syn.Weight)
			}
		}
	}
}
