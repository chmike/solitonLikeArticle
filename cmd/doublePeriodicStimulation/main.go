package main

import (
	"image"
	"image/color"
	"image/png"
	"log"
	"map2Dstudy/neural"
	"os"
)

func main() {
	const (
		width        = 200 // must be even
		height       = 100
		iters        = 300
		nWorkers     = 20
		EERadius     = 9
		EIRadius     = 5
		IERadius     = 5
		threshold    = .15
		wExcInit     = .5
		wInhInit     = 10.
		stimX1       = width / 4
		stimY1       = height / 2
		stimX2       = 3 * width / 4
		stimY2       = height / 2
		stimRadius   = 3
		stimPeriod1  = 7
		stimPhase1   = 0
		stimPeriod2  = 7
		stimPhase2   = 0
		stimPercent1 = 70
		stimPercent2 = 80
		fileName     = "doublePeriodicStimulation.mp4"
	)

	params := neural.DefaultParams()
	params.MaxAge = 7
	params.Threshold.Minimum = .05
	params.Threshold.Maximum = .50
	nn := neural.New(params)

	layerID := nn.AddLayer("map", width, height)
	nn.FillLayer(layerID, EERadius, EIRadius, IERadius, threshold, wExcInit, wInhInit)

	stimZone1 := nn.MakeStimulationZone(layerID, stimX1, stimY1, stimRadius)
	stimZone2 := nn.MakeStimulationZone(layerID, stimX2, stimY2, stimRadius)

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
			if (iter+stimPhase1)%stimPeriod1 == 0 && (iter < iters*stimPercent1/100 || iter > iters*stimPercent2/100) {
				nn.Stimulate(stimZone1)
			}
			if (iter+stimPhase2)%stimPeriod2 == 0 && iter < iters*stimPercent2/100 {
				nn.Stimulate(stimZone2)
			}
		},
		// asynchronous operation
		func(iter int, nn *neural.Network) {
			nn.FillFrameWithExcitatory(int(layerID), frame)
			record(frame)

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
}
