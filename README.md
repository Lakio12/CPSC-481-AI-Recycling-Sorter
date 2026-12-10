# CPSC-481-AI-Recycling-Sorter
Contributors: 
Marvin Fierro
Josh Navarro
Mitt Sampat
Paul Ungos
Nicholas Mooney

## Overview:
ML Recycling Sorter is a Python desktop application that helps users identify waste materials and provides general disposal guidance. Users can upload an image or capture a photo using a webcam. The application uses a trained EfficientNet-B0 model to classify the image into one of six categories: cardboard, glass, metal, paper, plastic or trash.

The interface displays the predicted category, confidence score and disposal guidance. Predictions below 60% confidence display a warning. Users should verify uncertain predictions and check local recycling requirements before disposing of an item.

## System Requirements:
- Development environment: Windows 11 with Python 3.14.3
- Tkinter, included in the standard Windows Python installation
- Optional webcam; images can also be uploaded
- Internet access to install dependencies

## Installation:
1. Download and extract the ZIP folder
2. Open a terminal in the project folder containing requirements.txt
3. Install dependencies:
   python -m pip install -r requirements.txt
4. Make sure the trained model file is located at:
   Models/efficientnet_b0_trashnet.pth

## Running the Application:
From the same project folder, run:
  python -m App.app

## Using the Application:
Click Upload Image to select a photo, or Take Picture to open the webcam. With the camera preview selected, press Spacebar to capture a photo. Press Q or Esc to cancel.

Click Classify to view the predicted category, confidence score and disposal guidance. Click Clear to reset the image and results.

Predictions below 60% confidence display a warning. Verify uncertain predictions and check local recycling requirements before disposal.
