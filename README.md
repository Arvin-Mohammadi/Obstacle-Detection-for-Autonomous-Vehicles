# Obstacle Detection for Autonomous Vehicles

</br>

<img width=100% src="https://github.com/user-attachments/assets/9617d87f-67ef-4d26-ba29-89e88c5a1fd6" />

</br>

Driver monitoring plays a critical role in ensuring the safety and optimizing the performance of self-driving cars. These systems leverage a variety of sensors and technologies to track the driver's behavior and detect signs of distraction or impairment. In complex driving situations or emergencies, the system smoothly transitions control back to the human driver. Additionally, driver monitoring facilitates data-driven improvements in autonomous driving algorithms by learning from the driver's interactions and preferences. This essential safety feature continuously supports the development and validation of self-driving technology, providing a safer and more efficient driving experience. Our approach to this challenge involves utilizing Object Detection with Yolo Ultralytics (Yolo-V5). During driving, individuals commonly engage in dangerous activities such as:

- Eating/Drinking
- Drowsy Driving
- Using a Phone
  - Texting
  - Speaking
- Driving Under Influence (Alcohol, Drugs, etc)
- Distracted Driving

With Object Detection, we can accurately identify whether the driver is eating/drinking, drowsy, or speaking on the phone. However, for the other activities (Texting, Driving under the influence of drugs, Distracted Driving), Yolo-V5 or object detection, in general, may not be the most suitable approach. Let's proceed step by step. The first model we need to implement is Yolo-V5, using "Transfer Learning" to detect five classes for us:

- `normal`: Driver at normal state of driving
- `drowsy`: Driver at drowsy state while driving
- `speaking`: Driver speaking on the phone while driving
- `eating`: Driver eating while driving
- `drinking`: Driver drinking while driving

</br>

<img width=100% src="https://github.com/user-attachments/assets/d9718cf6-a682-4e67-b8f1-2a64ccd9143f" />

</br>

By focusing on these classes, we can effectively monitor and enhance the safety of the driving experience.

</br>

# Virtual Environment

</br>

The first step is to make a virtual Environment. To install the virtual environment package to main Python branch:

```
	python -m pip install --user virtual env
```

To create the Python Virtual Env named: "my_env_name":

```
	python -m venv my_env_name
```

Activating the Virtual Env:

```
	.\my_env_name\scripts\activate
```

Before installing anything you need to go inside the virtual environment folder and inside the configuration file called: "pyvenv.cfg" change the line `include-system-site-packages = false` to `include-system-site-packages = true`. Upgrade Pip:

```
	pip install --upgrade pip
```

installing new packages:

```
	pip install -U --force-reinstall package_name
```

Install Jupyter Notebook:

```
	pip install -U --force-reinstall jupyter
```

for jupyter, note that you'll need to add the virtual enviornment to jupyter notebook using the command

```
	python -m ipykernel install --user --name=my_env_name
```

also if you want to later remove this kernel from jupyter notebook just use the command:

```
	python -m jupyter kernelspec uninstall my_env_name
```

</br>

# CARLA Simulation

</br>

<img width=100% src="https://github.com/user-attachments/assets/a6cf1154-04d0-48ac-b62c-2f350d88f091" />

You can download CARLA from `carla.org` and [sentedex](https://www.youtube.com/playlist?list=PLQVvvaa0QuDeI12McNQdnTlWz9XlCa0uo) has a good playlist on how to get started with CARLA and its integration with RL. According to the following path: `\CARLA\CARLA 9.5\PythonAPI\carla\dist\carla-0.9.5-py3.7-win-amd64.egg` you'll need the _python version 3.7 windows amd64_ so download that from the official python website (depending on the version of carla you'll be using, this might be different). Don't forget to add the python 3.7 to your system path. You'll need to install pygame and numpy (and any other module you'll use) for your python version 3.7

```
py -3.7 -m pip install --upgrade pip
py -3.7 -m pip install numpy pygame
```

CARLA uses TCP ports 2000 and 2001 by defaul, you'll need to open them (or if it's occupied, empty them), [here's how to open tcp ports](https://www.firehousesoftware.com/webhelp/FH/Content/FHEnterprise/FHEnterpriseInstallationGuide/24_StaticPort.htm). Open CARLA and then go the path `C:\CARLA\CARLA 9.5\PythonAPI\examples` then open cmd in that path and run this command:

```
py -3.7 spawn_npc.py -n 80
```

Which will spawn 80 vehicles to your CARLA server.

</br>

# Convolutional Neural Networks

</br>

Convolutional Neural Networks (CNN) can be quite challenging to understand, as I myself had struggled with it in the past. However, providing and example can help us understand the intuition behind CNNs. Assuming we have a picture of a given object (in this case a car), we want to detect using artificial intelligence. This object has some unique "features," such as the shape of the headlamps, the doors, or the edges of the rear spoiler.

<img width=100% src="https://github.com/user-attachments/assets/093469cf-4be1-478a-b196-f0506d3e9dd7" />

What CNN does is essentially learn these unknown features and searches for them inside the picture. The features are represented as [feature_1, feature_2, ..., feature_k]. For each value of "i" between 1 and k, CNN takes feature_i and looks for that specific feature within the picture. In the case of our car example, if CNN recognizes the "shape of the mirror" as an interesting feature during training, it will search for that specific feature in the image during prediction. If CNN finds that feature (mirror), it will identify the object it is attached to as a car.

</br>

# Yolo-V5 Setup

</br>

Yolo-V5 is an object detection model developed by ultralytics which was released in June 2020. Yolo-V5 has four main models and each of those four model will give different levels of performance. The output of Yolo contains three things:

1. Is object detected or not (Boolian)
2. The class of the detected object
3. The position of the detected object

First go to the [Pytorch Local Installation](https://pytorch.org/get-started/locally/) address. In the following section choose the appropriate installation version for your computer. Copy the output command and run it in your Virtual Env

<img width=100% src="https://github.com/user-attachments/assets/15d194f5-b622-48b5-a6ef-c3c7c03dbf8c" />

NOTE: If you choose the GPU-activated version with Cuda, you have to have the currect version of Cuda installed on your pc. Google Cuda version 11.8 (or your version) and open the first link which takes you to a page similar to this [CUDA Download Page](https://developer.nvidia.com/cuda-11-8-0-download-archive?target_os=Windows&target_arch=x86_64&target_version=10&target_type=exe_local). 

</br>

# Transfer Learning 

</br>

This approach involves leveraging the knowledge gained from pre-trained models to enhance the performance of new tasks. In the context of object detection for driver monitoring, transfer learning offers a practical solution to efficiently train accurate models. The process begins with a pre-trained model, such as Yolo-V5, which has already learned to recognize a wide range of objects in images. Instead of starting from scratch, this model's learned features and representations are repurposed for the specific task of detecting driver behaviors like eating, drinking, speaking on the phone, and more. This is particularly valuable as it reduces the need for massive amounts of labeled training data, which can be resource-intensive to collect and annotate.

In the Ghazal-Self-Driving-Car project, transfer learning is employed to fine-tune the Yolo-V5 model for the task of driver behavior detection. The initial training on a broad dataset allows the model to grasp fundamental visual patterns and features present in various objects. Then, during the fine-tuning stage, the model is trained on a smaller dataset containing specific driver behavior examples. This process helps the model specialize in identifying the behaviors relevant to driver monitoring. So basically, all of the model's layerz are frozen for the fine-tuning, excpet the last ReLU layer that is for final classification.

Using a Google Image Web-Scarper or something similar, you can gather your data. Upon gathering the images, you have to label each of them using a Label Image Application which can be installed using the following command:

```
git clone https://github.com/tzutalin/labelImg
```

you run the following commands for running the labelImg.py script and opening the application.

```
pip install pyqt5 lxml --upgrade
cd labelImg && pyrcc5 -o libs/resources.py resources.qrc
cd labelImg && python labelImg.py
```

It is advisable that you run these commands in CMD rather than Jupyter Notebook. The next step is to change 'dataset.yml' File. After labeling the dataset and saving the labels the direction (plus the important file locations) should look something like this:

```
root
    |
    yolov5
    |     |
    |     dataset.yml
    |
    labelImg
    |       |
    |       labelImg.py
    |
    data
        |
        images
        |
        labels
```

in dataset.yml file the overall structure should be something like the following:

```
path: ../data
train: images
val: images
test:

names:
  0: normal
  1: drowsy
  2: speaking
  3: eating
  4: drinking
```

run the following command to train data.

```
cd yolov5 && python train.py --img 320 --batch 4 --epochs 150 --data dataset.yml --weights yolov5s.pt --workers 1
```

run the following command to load custom model in Jupyter Notebook

```
model = torch.hub.load('ultralytics/yolov5', 'custom', path='yolov5/runs/train/exp12/weights/last.pt', force_reload=True)
```

<img width=100% src="https://github.com/user-attachments/assets/2a205cf9-2ab5-40d0-aa91-4183e2927443" />

The said method is from Nicholas Renotte YouTube Channel.

</br>

# Dataset Preparation

</br>

The web-scarper in the source files I found online for gathering images, all you need to do is to download the script and run the following command in your cmd:

```
    python web_scraper.py
```

There is also the "parsehub" software you can download and use. 

<img width=100% src="https://github.com/user-attachments/assets/1af75349-7b84-4c6d-ba1c-4b3f7057d07e" />

This is the script i've coded for gathering dataset from CARLA. all you have to do is run this file [spawn_vehicle](https://github.com/ArthasMenethil-A/Self-driving-car/blob/main/CARLA%20CODES/spawn_npc.py) to make a bunch of cars in CARLA and then run [my code](https://github.com/ArthasMenethil-A/CARLA/blob/main/CARLA%20CODES/object_detection_dataset.py)
run these commands on cmd

```
    py -3.7 spawn_vehicle.py -n 160
    py -3.7 object_detection_dataset.py
```

then in the window that appears push down "a" key to toggle autopilot and push "s" key to toggle save_data (which saves an image every 3 seconds to your hard drive) i've commented quite a bit in my code so you can probably analyse quite easily to make changes as you would want.

</br>

# Distance Approximation

</br>

In order to determine the distance from our camera to a known object or marker we're going to utilize Traingle Similarity. $F = \frac{P\times D}{W}$ where:

- $W$ is width of a known object
- $D$ = distance of the known object
- $P$ = apparent width in pixels
- $F$ = focal legnth

These are the steps to be taken for finding the distance approximation. Capture reference image: Measure the disntance from the object to the camera, capture a reference image and note down the measured distance. Measure the object width make sure that measurement units are kept for reference image and object width. 

```
INPUT: image 
OUTPUT: face width. 
```

this function will detect the object and return the object width in **pixel** values.

```
INPUT:
- measured distance (unit meters)
- real width (unit meters)
- width in image (unit pixels)
OUTPUT: $Focal length = measured_distance\times image_width/real_width$
```

```
INPUT:
- focal length (unit pixels)
- real width (unit meters)
- width in image (unit meters)
OUTPUT: $approximated distance = focal length \times real width/image width$
```

</br>

# References

</br>

- [Code Basics Tutorial](https://www.youtube.com/watch?v=ag3DLKsl2vk&ab_channel=codebasics)

- [Nicholas Renotte Tutorial](https://www.youtube.com/watch?v=tFNJGim3FXw&t=873s&ab_channel=NicholasRenotte)

- [YOLOv5: The Latest Model for Object Detection](https://medium.com/axinc-ai/yolov5-the-latest-model-for-object-detection-b13320ec516b)

- [YOLOv5 Main Repository](https://github.com/ultralytics/yolov5)

- [Find Distance from Camera to Object/Marker Using Python and OpenCV](https://pyimagesearch.com/2015/01/19/find-distance-camera-objectmarker-using-python-opencv/)

- [Real-time Distance Estimation Using OpenCV-Python](https://www.geeksforgeeks.org/realtime-distance-estimation-using-opencv-python/)

- [Object Detection Course](https://www.youtube.com/watch?v=yqkISICHH-U&ab_channel=NicholasRenotte)

- [Object Detection Training Notebook](https://github.com/ArthasMenethil-A/CARLA/blob/main/object%20detection/Training_model.ipynb)
