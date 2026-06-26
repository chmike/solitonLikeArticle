[![DOI](https://zenodo.org/badge/1281109596.svg)](https://doi.org/10.5281/zenodo.20921478)


# Soliton-like waves in a recurrent spiking neural network

This Golang project models a 2D recurrent spiking neural network with discrete
time and binary neuron response (spiking or silent). The synaptic weights apply
the STDP rule. The network has a ratio 50/50 of excitatory/inhibitory neurons.
A neuron connects (E->E, E->I, I->E) to other neurons in an isotropic circle
with initial uniform synaptic weights.

Such a network displays solitary waves. The wave period is changed by changing
the stimulation period. The propagation speed depends on the synaptic connection
radius.

![single periodic stimulation generating periodic solitary waves](saved/singlePeriodicStimulation.gif)

These soliton-like waves annihilate on collision. The synaptic weights learn the
propagation direction and will block a wave propagating in the reverse direction.
The annihilation frontier defines thus delimited zones.

![double periodic stimulation showing solitary wave annihilation](saved/doublePeriodicStimulation.gif)

## Usage

The package `neural` contains the code to simulate a recurrent spiking neural network. Programs are in the cmd subdirectory.

The programs depends on the presence of the `ffmpeg` program to generate the mp4 files. The program `mpv` is recommended to view the `mp4`.

### Installing go, ffmpeg and mpv

Follow [the instructions given here](https://go.dev/doc/install).

Install `ffmpeg` as it is used to generate the mp4 files. Convert mp4 to gif: `ffmpeg -i singlePeriodicStimulation.mp4 singlePeriodicStimulation.gif`. Extract only part of it: `ffmpeg -i input.mp4 -t 9 -vf "fps=15" output.gif`. Convert mp4 into a sequence of png images: `ffmpeg -i simulation.mp4 frames/frame_%04d.png`.

Install the `mpv`program as well as it is convenient for viewing the `mp4` files.
Use the command `mpv --pause --fs file.mp4` to view the video. Type `?` to display
the help. The space bar starts and pause the video, the `.` displays the next frame
and `,` displays the previous frame.

### Install the external dependencies

Enter the project directory and type the
command `go get ./...` to install the required go external packages used by this
project.

### Execute the commands

Enter the desired program directory (e.g. `cmd/singlePeriodicStimulation`) and type the command `go run .`. This will execute the program and generate the output files.
