package neural

import (
	"fmt"
	"os"
	"os/exec"
)

// NewVideoRecorder creates a video with the successive frames. The video is terminated
// when a nil frame is given. fileName is for instance "output.mp4".
func NewVideoRecorder(width, height int, fileName string) func([]byte) {
	if width&1 == 1 {
		panic("NewVideoRecorder: width must be even")
	}
	frameLen := width * height
	cmd := exec.Command("ffmpeg",
		"-framerate", "25",
		"-f", "rawvideo",
		"-pix_fmt", "gray",
		"-s", fmt.Sprintf("%dx%d", width, height),
		"-i", "pipe:0",
		"-c:v", "libx264",
		"-crf", "0",
		"-preset", "veryslow",
		fileName,
	)
	stdin, err := cmd.StdinPipe()
	cmd.Stderr = os.Stderr
	if err != nil {
		panic(fmt.Sprintf("NewVideoRecorder: StdinPipe: %v", err))
	}
	if err := cmd.Start(); err != nil {
		panic(fmt.Sprintf("NewVideoRecorder: Start: %v", err))
	}
	var done bool
	return func(frame []byte) {
		if done {
			return
		}
		if frame == nil {
			done = true
			stdin.Close()
			cmd.Wait()
			return
		}
		if len(frame) != frameLen {
			panic(fmt.Sprintf("NewVideoRecorder: frame length %d, expected %d", len(frame), frameLen))
		}
		if _, err := stdin.Write(frame); err != nil {
			panic(fmt.Sprintf("NewVideoRecorder: Write: %v", err))
		}
	}
}

func makeTestVideo(width, height int, fileName string) {
	// make sure width is even
	if width&1 == 1 {
		width++
	}
	record := NewVideoRecorder(width, height, fileName)

	frame := make([]byte, width*height)
	xDim, yDim := width-1, height-1
	dx, dy := 1, 1
	var x, y int

	for range 1000 {
		frame[y*width+x] = 0xFF
		frame[y*width+x+1] = 0xFF
		frame[(y+1)*width+x] = 0xFF
		frame[(y+1)*width+x+1] = 0xFF
		record(frame)
		frame[y*width+x] = 0
		frame[y*width+x+1] = 0
		frame[(y+1)*width+x] = 0
		frame[(y+1)*width+x+1] = 0
		x += dx
		y += dy
		if x < 0 || x >= xDim {
			dx = -dx
			x += 2 * dx
		}
		if y < 0 || y >= yDim {
			dy = -dy
			y += 2 * dy
		}
	}
	record(nil)
}

// FillFrameWithExcitatory fills the frame with the excitatory spiking status.
// Requires the frame size is XDim*YDim.
func (nn *Network) FillFrameWithExcitatory(layerID int, frame []byte) {
	layer := &nn.Layer[layerID]
	var i int
	for y := range layer.YDim {
		for x := range layer.XDim {
			if nn.Spikes[layer.Excitatory[x][y]] == 0 {
				frame[i] = 0x00
			} else {
				frame[i] = 0xFF
			}
			i++
		}
	}
}

// FillFrameWithInhibitory fills the frame with the inhibitory spiking status.
// Requires the frame size is XDim*YDim.
func (nn *Network) FillFrameWithInhibitory(layerID int, frame []byte) {
	layer := &nn.Layer[layerID]
	var i int
	for x := range layer.XDim {
		for y := range layer.YDim {
			if nn.Spikes[layer.Inhibitory[x][y]] == 0 {
				frame[i] = 0x00
			} else {
				frame[i] = 0x80
			}
			i++
		}
	}
}
