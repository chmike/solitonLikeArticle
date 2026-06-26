package main

import (
	"fmt"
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
		iters      = 1000
		nWorkers   = 20
		EERadius   = 9
		EIRadius   = 5
		IERadius   = 5
		threshold  = .15
		wExcInit   = .5
		wInhInit   = .5 // set to .5 for fibrillation
		stimX      = width / 2
		stimY      = height / 2
		stimRadius = 3
		stimPeriod = 7
		fileName   = "fibrillation.mp4"
	)

	params := neural.DefaultParams()
	params.MaxAge = 7
	params.Threshold.Minimum = .05
	params.Threshold.Maximum = .50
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

	// perform the simulation
	nn.Run(iters, nWorkers,
		// synchronous operation
		func(iter int, nn *neural.Network) {
			// stimulate periodically
			if iter%stimPeriod == 0 && iter < iters*90/100 {
				nn.Stimulate(stimZone)
			}
		},
		// asynchronous operation
		func(iter int, nn *neural.Network) {
			// record excitory neuron map in a frame
			nn.FillFrameWithExcitatory(int(layerID), frame)
			record(frame)
		})

	// close and save video recording
	record(nil)
	elapsed := time.Since(start)
	fmt.Println("elapsed:", elapsed)
	fmt.Println("neurons:", len(nn.Neuron))
	fmt.Println("synapse:", len(nn.Synapse))
}
