# Autonomous-Vehicle-2020

This repository is dedicated to study the following:

- Simulation in CARLA
- Image Detection using YOLO-V5
- Distance Estimation Based on 2D Images

The newer version of this repository is available in the following [link](https://github.com/ArthasMenethil-A/Autonomous-Vehicle-2021)

# CARLA

![Untitled](https://github.com/user-attachments/assets/987e07a8-5f68-429e-9aab-dfcb5b74a989)

- you can download the version of CARLA you need from this link: [CARLA WEBSITE](https://carla.org/)
- and this is a [good playlist](https://www.youtube.com/playlist?list=PLQVvvaa0QuDeI12McNQdnTlWz9XlCa0uo) on how to get started with CARLA plus he codes a bunch of stuff using RL.

-- setup carla using the following steps --------------------------------------------------------------------------------------

1. **where to download**: go to [this link](https://github.com/carla-simulator/carla/blob/master/Docs/download.md) and get the _version 9.5 CARLA_

2. **what version of python is needed?**: according to the following path: <br /> `\CARLA\CARLA 9.5\PythonAPI\carla\dist\carla-0.9.5-py3.7-win-amd64.egg` <br /> you'll need the _python version 3.7 windows amd64_ so download that from the official python website (depending on the version of carla you'll be using, this might be different)

3. **can you give me an example of running a code ?**: you should note the following
   - don't forget to add the python 3.7 to your system path [check here if you don't know how to do that](<https://docs.microsoft.com/en-us/previous-versions/office/developer/sharepoint-2010/ee537574(v=office.14)>)
   - you'll need to install pygame and numpy (and any other module you'll use) for your python version 3.7
     ```
     py -3.7 -m pip install --upgrade pip
     py -3.7 -m pip install numpy pygame
     ```
   - CARLA uses TCP ports 2000 and 2001 by defaul, you'll need to open them (or if it's occupied, empty them), [here's how to open tcp ports](https://www.firehousesoftware.com/webhelp/FH/Content/FHEnterprise/FHEnterpriseInstallationGuide/24_StaticPort.htm)
   - open CARLA and then go the path <br /> `C:\CARLA\CARLA 9.5\PythonAPI\examples` <br /> then open cmd in that path and run this command:
     ```
     py -3.7 spawn_npc.py -n 80
     ```
     this will spawn 80 vehicles to your carla server

# DATASET

here's how you can gather some decent datasets:

### WEB-SCRAPING:

1. GOOGLE IMAGE: here's a little [script](https://github.com/ArthasMenethil-A/CARLA/blob/main/other%20code/web_scraper.py) i've coded for web-scraping, all you need to do is to download the script and run the following command in your cmd:

```
    python web_scraper.py
```

2. PARSEHUB: there is also the "parsehub" software you can download and use. (just google parsehub)

### CARLA:

![1245568](https://github.com/user-attachments/assets/1689eb20-19fe-48db-b4c2-fba4761f1f46)

this is the script i've coded for gathering dataset from carla. all you have to do is run this file [spawn_vehicle](https://github.com/ArthasMenethil-A/Self-driving-car/blob/main/CARLA%20CODES/spawn_npc.py) to make a bunch of cars in CARLA and then run: [my code](https://github.com/ArthasMenethil-A/CARLA/blob/main/CARLA%20CODES/object_detection_dataset.py)
run these commands on cmd

    py -3.7 spawn_vehicle.py -n 160
    py -3.7 object_detection_dataset.py

then in the window that appears push down "a" key to toggle autopilot and push "s" key to toggle save_data (which saves an image every 3 seconds to your hard drive)
i've commented quite a bit in my code so you can probably analyse quite easily to make changes as you would want

# FINE-TUNING YOLO

![detected_picture](https://github.com/user-attachments/assets/6dd534dc-993f-49f4-994a-ba2998b10b22)

so here we can use **Transfer Learning and Fine Tuning** to build an accurate model that doesn't use a lot of computational power.

if you want to see what does yolo looks while running on CARLA, you can run [my script](https://github.com/ArthasMenethil-A/CARLA/blob/main/CARLA%20CODES/object_detection_dataset.py) by entering the following commands on cmd:
`     py -3.7 spawn_vehicle.py -n 160 
    py -3.7 object_detection_dataset.py 
    `
and then press 'd' key and that will save a picture to your default path with applied object detection (real time object detection was really demanding with CARLA running)

## Steps for using yolo from scratch

1. make a virtual environment.

use the following command in cmd or terminal:

```
    python -m venv virtual_environment_name
```

and then for activating this virtual environment you can use the following command in windows:

```
    .\virtual_environment_name\scripts\activate
```

and the similar command for linux is:

```
    source virtual_environment_name/bin/activate
```

2. find the compatible versions of "torch" and "CUDA", you can check [this link](https://pytorch.org/get-started/locally/) for choosing the version of torch you want to use. then you can find the compatible version of cuda in [this link](https://developer.nvidia.com/cuda-toolkit-archive)

3. pip install numpy, jupyter notebook, pandas, cv2 in your virtual environment

- NOTE: when you run the command `pip install numpy` when your virtual environment it might say requirements already met or that it is now installed but when you want to import the numpy or use it anywhere, you get an error `no module named numpy` in that case you should use `pip install -U --force-reinstall numpy`
- NOTE: you might get permission error in your virtual environment. the way to resolve this is to go to the path `virtual_environment_name\pyvenv.cfg` and in that file, change the line `include-system-site-packages = false` to `include-system-site-packages = true`

4. add your virtual envirnment to ipykernel

```
    python -m ipykernel install --user --name=virtual_environment_name
```

5. run the jupyter notebook script in [this file](https://github.com/ArthasMenethil-A/Self-driving-car/blob/main/object%20detection/Yolo_Fine_Tuning.ipynb)

- follow the steps from [this video](https://www.youtube.com/watch?v=tFNJGim3FXw&list=WL&index=1&t=1282s&ab_channel=NicholasRenotte) if you didn't understand the steps

# DISTANCE APPROXIMATION

In order to determine the distance from our camera to a known object or marker we're going to utilize Traingle Similarity.
$$F = \frac{P\times D}{W}$$
where:

- $W$ is width of a known object
- $D$ = distance of the known object
- $P$ = apparent width in pixels
- $F$ = focal legnth

## Theory

These are the steps to be taken for finding the distance approximation

### Step 1 (Reference Image)

Capture reference image: Measure the disntance from the object to the camera, capture a reference image and note down the measured distance.

### Step 2 (Measurement)

Measure the object width make sure that measurement units are kept for reference image and object width

### Step 3 (Object Detection)

**INPUT: image
OUTPUT: face width**
this function will detect the object and return the object width in **pixel** values.

### Step 4 (Focal Length Finder)

**INPUT:**
**- measured distance (unit meters)**
**- real width (unit meters)**
**- width in image (unit pixels)**
**OUTPUT: $Focal length = measured_distance\times image_width/real_width$**

### Step 5 (Distance Finder)

**INPUT:**
**- focal length (unit pixels)**
**- real width (unit meters)**
**- width in image (unit meters)**
**OUTPUT: $approximated distance = focal length \times real width/image width$**

## Python Implementation

## source

[Find distance from camera to object/marker using python and OpenCV](https://pyimagesearch.com/2015/01/19/find-distance-camera-objectmarker-using-python-opencv/)
[Real-time Distance Approximation using openCV-Python](https://www.geeksforgeeks.org/realtime-distance-estimation-using-opencv-python/)

# OTHER RESOURCES

1. in this step i'll introduce a good source for learning how object detection works: [object detection course](https://www.youtube.com/watch?v=yqkISICHH-U&ab_channel=NicholasRenotte)
   i've cleaned up and commented a bit on the source code of this course in this file so it might be a little easier to understand: [object detection file](https://github.com/ArthasMenethil-A/CARLA/blob/main/object%20detection/Training_model.ipynb)

# Autonomous-Vehicle-2021

This repository is dedicated to study the following:

- A brief study of CNNs
- Implementing Web-scraper for dataset gathering
- Image Detection using YOLO-V5

![3-1024x630-1024x630](https://github.com/ArthasMenethil-A/Ghazal-Self-Driving-Car/assets/69509720/7c0e8572-2afd-472a-a1e6-e665990b3c47)

Overview:

- Driver Monitoring
  - Introduction
  - Yolo-V5
    - Convolutional Neural Networks (CNNs)
    - Yolo-V5 Setup
    - Yolo-V5 Training
  - Dataset Preparation
  - Results

## DRIVER MONITORING

---

Driver monitoring plays a critical role in ensuring the safety and optimizing the performance of self-driving cars. These systems leverage a variety of sensors and technologies to track the driver's behavior and detect signs of distraction or impairment. In complex driving situations or emergencies, the system smoothly transitions control back to the human driver. Additionally, driver monitoring facilitates data-driven improvements in autonomous driving algorithms by learning from the driver's interactions and preferences. This essential safety feature continuously supports the development and validation of self-driving technology, providing a safer and more efficient driving experience.

### Introduction

---

Our approach to this challenge involves utilizing Object Detection with Yolo Ultralytics (Yolo-V5). During driving, individuals commonly engage in dangerous activities such as:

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

![Untitled-1](https://github.com/ArthasMenethil-A/Ghazal-Self-Driving-Car/assets/69509720/47b1a1e0-2eaa-4fc9-a8de-ed31a7fa96b9)

By focusing on these classes, we can effectively monitor and enhance the safety of the driving experience.

### Yolo-V5

---

Yolo-V5 is an object detection model developed by ultralytics which was released in June 2020. Yolo-V5 has four main models and each of those four model will give different levels of performance. [3]

The output of Yolo contains three things [1]:

1. Is object detected or not (Boolian)
2. The class of the detected object
3. The position of the detected object

#### Convolutional Neural Networks

---

Convolutional Neural Networks (CNN) can be quite challenging to understand, as I myself had struggled with it in the past. However, providing and example can help us understand the intuition behind CNNs. Assuming we have a picture of a given object (in this case a car), we want to detect using artificial intelligence. This object has some unique "features," such as the shape of the headlamps, the doors, or the edges of the rear spoiler.

![Untitled-2](https://github.com/ArthasMenethil-A/Ghazal-Self-Driving-Car/assets/69509720/eca56bd0-102d-4ebf-af4b-1100aac3a894)

What CNN does is essentially learn these unknown features and searches for them inside the picture. The features are represented as [feature_1, feature_2, ..., feature_k]. For each value of "i" between 1 and k, CNN takes feature_i and looks for that specific feature within the picture. In the case of our car example, if CNN recognizes the "shape of the mirror" as an interesting feature during training, it will search for that specific feature in the image during prediction. If CNN finds that feature (mirror), it will identify the object it is attached to as a car.

For further information about CNN, you can refer to this [Medium Article](https://towardsdev.com/lenet-5-theory-cnn-gd-sgd-dropout-maxpool-lenet-5-ba7863360bdd)

#### Yolo-V5 Setup

---

**Step 1: Virtual Environment**

The first step is to make a virtual Environment, you can find details of making a virtual environemnt using Python in the following link:

[HOW TO MAKE A VIRTUAL ENV](https://github.com/ArthasMenethil-A/Ghazal-Self-Driving-Car/blob/main/Research/Yolo%20Setup/Virtual%20Env/README.md)

**Step 2: Install Pytorch and Cuda**

First go to the [Pytorch Local Installation](https://pytorch.org/get-started/locally/) address. In the following section choose the appropriate installation version for your computer. Copy the output command and run it in your Virtual Env

![Untitled-2](https://github.com/ArthasMenethil-A/Ghazal-Self-Driving-Car/assets/69509720/287fd88c-3a69-469b-932d-893bcaec10c9)

NOTE: If you choose the GPU-activated version with Cuda, you have to have the currect version of Cuda installed on your pc. Google Cuda version 11.8 (or your version) and open the first link which takes you to a page similar to this [CUDA Download Page](https://developer.nvidia.com/cuda-11-8-0-download-archive?target_os=Windows&target_arch=x86_64&target_version=10&target_type=exe_local)

**Step 3: Use Default Model**

The following jupyter notebook contains the code necessary for Using Yolo-V5 for a given image.

[Yolo-V5 Default Model Jupyter Notebook](https://github.com/ArthasMenethil-A/Ghazal-Self-Driving-Car/blob/main/Python/yolov5.ipynb)

![1](https://github.com/ArthasMenethil-A/Ghazal-Self-Driving-Car/assets/69509720/e11981fa-c82e-41a2-82fc-f31c191b4ceb)

#### Yolo-V5 Training

---

**WHAT IS TRANSFER LEARNING**

This approach involves leveraging the knowledge gained from pre-trained models to enhance the performance of new tasks. In the context of object detection for driver monitoring, transfer learning offers a practical solution to efficiently train accurate models. The process begins with a pre-trained model, such as Yolo-V5, which has already learned to recognize a wide range of objects in images. Instead of starting from scratch, this model's learned features and representations are repurposed for the specific task of detecting driver behaviors like eating, drinking, speaking on the phone, and more. This is particularly valuable as it reduces the need for massive amounts of labeled training data, which can be resource-intensive to collect and annotate.

In the Ghazal-Self-Driving-Car project, transfer learning is employed to fine-tune the Yolo-V5 model for the task of driver behavior detection. The initial training on a broad dataset allows the model to grasp fundamental visual patterns and features present in various objects. Then, during the fine-tuning stage, the model is trained on a smaller dataset containing specific driver behavior examples. This process helps the model specialize in identifying the behaviors relevant to driver monitoring. So basically, all of the model's layerz are frozen for the fine-tuning, excpet the last ReLU layer that is for final classification.

**Step 1: Labeling Training Data**

Using a [Google Image Web-Scarper](<>) or something similar, you can gather your data. Upon gathering the images, you have to label each of them using a Label Image Application which can be installed using the following command:

```
git clone https://github.com/tzutalin/labelImg
```

you run the following commands for running the labelImg.py script and opening the application.

```
pip install pyqt5 lxml --upgrade
cd labelImg && pyrcc5 -o libs/resources.py resources.qrc
cd labelImg && python labelImg.py
```

NOTE: it is advisable that you run these commands in CMD rather than Jupyter Notebook.

**Step 2: Changing 'dataset.yml' File**

After labeling the dataset and saving the labels the direction (plus the important file locations) should look something like this:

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

**Step 3: Training**

run the following command to train data.

```
cd yolov5 && python train.py --img 320 --batch 4 --epochs 150 --data dataset.yml --weights yolov5s.pt --workers 1
```

**Step 4: Testing**

run the following command to load custom model in Jupyter Notebook

```
model = torch.hub.load('ultralytics/yolov5', 'custom', path='yolov5/runs/train/exp12/weights/last.pt', force_reload=True)
```

![68747470733a2f2f692e6962622e636f2f5a4c38645735532f64657465637465642d706963747572652e6a7067 jpg](https://github.com/ArthasMenethil-A/Ghazal-Self-Driving-Car/assets/69509720/442950dd-1c30-4885-b6ad-3d5d53aa7f08)

**Finally**

The said method is from Nicholas Renotte YouTube Channel (Reference [2])

All of the code needed is included in the

[Yolo-V5 Training Jupyter Notebook](https://github.com/ArthasMenethil-A/Ghazal-Self-Driving-Car/blob/main/Python/yolov5_finetuning.ipynb)

### Dataset Preparation

---

For gathering data we'll use Google Image and a python script for web-scraping. The Python script is linked below:

[Python Web-Scraper](https://github.com/ArthasMenethil-A/Ghazal-Self-Driving-Car/tree/main/Research/Dataset)

### Results

---

## References

---

[1] [Code Basics Tutorial](https://www.youtube.com/watch?v=ag3DLKsl2vk&ab_channel=codebasics)

[2] [Nicholas Renotte Tutorial](https://www.youtube.com/watch?v=tFNJGim3FXw&t=873s&ab_channel=NicholasRenotte)

[3] [YOLOv5 - medium article](https://medium.com/axinc-ai/yolov5-the-latest-model-for-object-detection-b13320ec516b)

[4] [Yolo Main Repository](https://github.com/ultralytics/yolov5)

# VIRTUAL ENVIRONMENT IN PYTHON

---

this script follows a standard procedure to making a new virtual environment using python in windows

## Creating the Virtual Env

---

to install the virtual environment package to main Python branch:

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

## Installing Dependencies

---

before installing anything you need to go inside the virtual environment folder and inside the configuration file called: "pyvenv.cfg" change the line `include-system-site-packages = false` to `include-system-site-packages = true`.

Upgrade Pip:

```
	pip install --upgrade pip
```

installing new packages:

```
	pip install -U --force-reinstall package_name
```

## Installing Jupyter Notebook (Optional)

---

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
