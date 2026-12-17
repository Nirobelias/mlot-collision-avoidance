# MLoT collision avoidance

A model car with one small camera that keeps its lane, judges how far away an obstacle is, and brakes by itself.

**[Try it in your browser](https://nirobelias.github.io/eliashossen/lab.html#car)**

![A model car on a test track with a toy pedestrian ahead](docs/cover.jpg)
<sub>Illustration made with Gemini. Not a photograph of the paper's car.</sub>

![What the camera sees, with the network's estimates](docs/camera.png)
<sub>Real output: generated 96x96 camera views with the network's estimates.</sub>

This is a new, open implementation of the method in:

> Matsive Ali, Anik Saha, Md Elias Hossen, Seedahmed S. Mahmoud, Md. Rokunuzzaman, Harun Chowdhury. *Sustainable Vehicle Obstacle Detection and Collision Avoidance Machine Learning of Things (MLoT) System.* 5th International Conference on Energy and Power (ICEP 2024). [Paper](https://www.researchgate.net/publication/386574083_Sustainable_Vehicle_Obstacle_Detection_and_Collision_Avoidance_Machine_Learning_of_Things_MLoT_System)

It is not the code, data or car used in the paper. The results below come from simulation, not from a real car.

## How it follows the paper

| In the paper | Here |
|---|---|
| 96x96 grey images from an ESP32-CAM | The same |
| MobileNetV2 trained in Edge Impulse on 2,000 photos | A 39,000-parameter MobileNetV2-style network in PyTorch, trained on generated camera views |
| Pedestrians, cars, motorcycles and road lines | The same |
| Distance from pixel height (eq. 2) | Pinhole form `D = f H / h`, plus a tool to fit the paper's straight line to your camera |
| Safe distance, braking and stopping distance (eq. 1 to 9) | [`mlot/physics.py`](mlot/physics.py), tested against the computed columns of Table 2 |
| Algorithm 1: lane first, then obstacles | [`mlot/controller.py`](mlot/controller.py). Braking is checked on every frame, so a car that loses a road line still brakes. `paper_order=True` restores the original order |
| TB6612FNG driver, plugging brake | [`firmware/`](firmware) |

## Results in simulation

- Of 2,165 objects in 3,000 unseen images, the network found and named **92%** correctly and missed 2%. The main mix-up is between pedestrians and motorcyclists. It raised about 6 false alarms per 100 images.
- Road lines were judged correctly in 99.8% of images.
- Pixel height, which sets the distance, had a median error of 4.6%.

**Reaction time matters more than the brakes.** The paper measured an average processing time of 797 ms and tested a 50 cm braking distance. With those two numbers the simulated car stops at up to 0.5 m/s, but at 0.6 m/s it hits the obstacle in all 12 runs. It covers 48 cm before the brakes even start. Cutting the delay to 400 ms leaves 16 cm to spare.

![Space left in front of the car against speed, for three delays](docs/stopping.png)

Every number is in [`docs/results.json`](docs/results.json). `python evaluate.py` makes them again.

## Run it

```
pip install -r requirements.txt
python -m pytest
python evaluate.py
```

To train the network again: `pip install torch onnx`, then `python train.py` (about 20 minutes on one CPU core).

## Put it on a car

You need an ESP32-CAM (AI Thinker) with PSRAM, a TB6612FNG driver and two gear motors.

| ESP32-CAM | TB6612FNG |
|---|---|
| GPIO 14, 15 | AIN1, AIN2 (left motor) |
| GPIO 13, 2 | BIN1, BIN2 (right motor) |
| 3V3 | PWMA, PWMB, STBY, VCC |

```
cd firmware
pio run -t upload
```

The network and controller are plain C++ in `firmware/include`. The tests compile them on a PC and check that they give the same answers as the Python version. **`main.cpp`, which handles the camera, motors and Wi-Fi, has not been compiled for or run on a real board yet.** Before driving:

1. Lift the wheels and check that both motors turn the right way.
2. Set `FOCAL_PX` and `REAL_HEIGHT_CM` in `controller.h` for your lens and obstacles.
3. Measure `SPEED_AT_CRUISE` in `main.cpp`. There is no wheel sensor.
4. Read the `ms` value on the serial monitor. That is your real delay, so use it to choose a safe speed.

The network was trained on drawings, so expect to retrain it on photos from your own camera. This is a research model. Do not use it on a road vehicle.

## Licence

MIT
