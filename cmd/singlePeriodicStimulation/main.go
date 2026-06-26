package main

import (
	"fmt"
	"image"
	"image/color"
	"image/png"
	"log"
	"map2Dstudy/neural"
	"os"
	"time"
)

func main() {
	start := time.Now()
	const (
		width      = 200 // must be even
		height     = 100
		iters      = 300
		nWorkers   = 20
		EERadius   = 9
		EIRadius   = 5
		IERadius   = 5
		threshold  = .15
		wExcInit   = .5
		wInhInit   = 10.
		stimX      = width / 2
		stimY      = height / 2
		stimRadius = 3
		stimPeriod = 7
		percentage = 90
		fileName   = "singlePeriodicStimulation.mp4"
	)

	params := neural.DefaultParams()
	params.MaxAge = stimPeriod
	params.Threshold.Minimum = .05
	params.Threshold.Maximum = .50
	// params.WSTDP.LTPA = 1.
	// params.WSTDP.LTPB = 1e-4

	nn := neural.New(params)

	layerID := nn.AddLayer("map", width, height)
	nn.FillLayer(layerID, EERadius, EIRadius, IERadius, threshold, wExcInit, wInhInit)

	stimZone := nn.MakeStimulationZone(layerID, stimX, stimY, stimRadius)
	os.Remove(fileName)
	record := neural.NewVideoRecorder(width, height, fileName)
	frame := make([]byte, width*height)

	if err := nn.Check(); err != nil {
		log.Fatal(err)
	}

	// create kymograph
	img := image.NewGray(image.Rect(0, 0, width, iters))
	y := height / 2
	neuronIDs := make([]uint32, width)
	for x := range width {
		neuronIDs[x] = nn.Layer[layerID].Excitatory[x][y]
	}

	// perform the simulation
	nn.Run(iters, nWorkers,
		// synchronous operation
		func(iter int, nn *neural.Network) {
			// stimulate periodically
			if iter%stimPeriod == 0 && iter < iters*percentage/100 {
				nn.Stimulate(stimZone)
			}
		},
		// asynchronous operation
		func(iter int, nn *neural.Network) {
			// record excitatory neuron map in a frame
			nn.FillFrameWithExcitatory(int(layerID), frame)
			record(frame)

			// record inhibitory neuron map in a frame
			// nn.FillFrameWithInhibitory(int(layerID), frame)
			// record(frame)

			// fill kymograph
			for x := range width {
				if nn.Spikes[neuronIDs[x]] != 0 {
					img.SetGray(x, iter, color.Gray{255})
				}
			}
		})

	// close and save video recording
	record(nil)

	// save kymograph
	file, err := os.Create("kymograph.png")
	if err != nil {
		log.Fatal(err)
	}
	png.Encode(file, img)
	file.Close()

	fmt.Println("elapsed:", time.Since(start))
}
