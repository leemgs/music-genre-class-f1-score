<p align="center">
  <img src="assets/repo-logo.svg" alt="music-genre-class-f1-score logo" width="100%">
</p>

# Welcome to my music genre classification project for final exam on 산업인공지능(SFC5015_41).

I set-up a below system environment to develop a music genres classfication software:
* https://github.com/leemgs/music-genre-class-f1-score (GitHub Repository)
 * Ubuntu 18.04 (LTS x86_64)
 * Anaconda3 (20200210)
   * Jupyter 1.0
   * Python 3.6
   * Tensorflow 2.0.1
   * Keras 2.3.1


This repository consists of development code that classifies music genre according to the following six genres: 
* Dataset: (1)Classical, (2)Hiphop, (3)Jazz, (4)Metal, (5)Pop, and (6)Rock


### Repository structure
```
svm/   Classical ML pipeline
  convert-to-wav.py          .au -> .wav with sox (deletes only successfully converted .au files; refuses overwrite)
  extract-features-FFT.py    writes <file>.fft.npy (10,000 FFT magnitudes (short clips zero-padded))
  extract-features-MFCC.py   writes <file>.ceps.npy (python_speech_features MFCC)
  plot_spectrogram.py        spectrogram grid of a directory -> Spectrogram.png
  run.sh                     copies ./genres.backup to genres.FFT / genres.MFCC and extracts features
  train-classify-2020*.ipynb Logistic / KNN / SVM training and F1-score reports (dated runs)
cnn/   Deep learning pipeline (notebooks, run in order)
  01_Data_Gathering.ipynb    ../data/wavfiles -> ../data/genre.csv, ../data/genre_mel_specs.csv
  02_Data_Cleaning.ipynb     -> ../data/genre_clean.csv, ../data/genre_mel_specs_clean.csv
  03_EDA.ipynb               exploratory analysis
  04_CNN*.ipynb              CNN on mel spectrograms (dated runs, 82%–85%)
  00-Test-Simple-CNN.ipynb, 05_CNN_Exploration.ipynb   experiments
image/ confusion matrices used below
```

### Features used: 
* FFT (Fast Fourier Transform):
  * F1-score: ~ 50%.

* MFCC (Mel-Frequency Cepstral Coefficients):
  * F1-score: ~ **78%**.


### Choice of classifier:
* Classical Machine Learning:
  * Logistic Regression Classifier (Logistic)
  * KNeighbors Classifier (KNN)
  * Support Vector Machine (SVM)
* Deep Learning: (**Caution**: Use lots of Nvidia GPUs because a training time is too long.)
  * FFNN
    * F1-score: ~ 71%.
  * CNN
    * F1-score: ~ **85%**.
  * Pre-trained network: Desenet, Efficientnet

## How to use:


#### Set-up Evaluation Environment
* Install (Ana)conda environment on Ubuntu 18.04 LTS (x86-64)
```bash
invain@u1804$ curl -O https://repo.anaconda.com/archive/Anaconda3-2020.02-Linux-x86_64.sh
invain@u1804$ bash Anaconda3-2020.02-Linux-x86_64.sh
invain@u1804$ source ~/.bashrc
invain@u1804$ conda create -n python36 python=3.6
invain@u1804$ conda info --env
invain@u1804$ conda activate python36
(python36)$ conda install jupyter notebook
(python36)$ jupyter-notebook --debug

```

#### Clasical Machine Learning (./svm/ folder):
* Download a dataset for a training: 
  * Get the dataset from [https://canvas.skku.edu](https://canvas.skku.edu) - **SFC5015_41** - Week06 (exec-06-music-class.zip)
    * You can also get the GTZAN dataset (*.wav) at http://opihi.cs.uvic.ca/sound/genres.tar.gz
  * Extract into a suitable directory: WORK_DIR (e.g., /work2/final/music-genre-class-f1-score/genres.backup/)

* Python packages: `scipy`, `numpy`, `python_speech_features`, `scikit-learn`, `matplotlib`, `lightgbm`
  (`run.sh` can install the conda packages when `INSTALL_PACKS=1`); `convert-to-wav.py` needs `sox`.
* `run.sh` expects the dataset at `svm/genres.backup/<genre>/*.wav` (the script runs relative to its own directory). It recreates the two feature directories; the backup remains unchanged. Feature extractors process only WAV files and can be rerun without interpreting generated feature files as audio. MFCC uses the actual WAV sample rate.
* Execute the "**run.sh**" file to do a feature task with FFT & MFCC:
  * Run the "extract-features-FFT.py" file on each dataset sub-directory of WORK_DIR.
  * Run the "extract-features-MFCC.py" file on each dataset sub-directory of WORK_DIR.

* Jupyter Notebooks
  * Train and Classify with a "**train-classify-2020*.ipynb**" notebook (e.g. `train-classify-20200523-1900.ipynb`).
  * Run it with an interactive Jupyter-notebook software.
  * Then, calculate a precision, recall, and F1-score for performance evaluation.

* Confusion Matrix

![Confusion Matrix for SVM](./image/confusion-matrix-ml.png)

* F1-score of SVM
```bash
           precision    recall  f1-score   support

   classical       0.92      1.00      0.96        24
      hiphop       0.61      0.79      0.69        24
        jazz       0.78      0.50      0.61        28
         pop       0.90      0.86      0.88        21
        rock       0.71      0.81      0.76        27
       metal       0.83      0.77      0.80        26

   micro avg       0.78      0.78      0.78       150
   macro avg       0.79      0.79      0.78       150
weighted avg       0.79      0.78      0.78       150

```
 
#### Deep Learning (./cnn/ folder):

* Download a dataset for a training:
**IMPORTANT NOTE:** the data was too large to store on GitHub.
After downloading the data (*.wav), I combined all of the files into a single folder called "wavfiles." 
For the code to run, this folder must be placed in a "data" folder at the repository root
(the notebooks read `../data/wavfiles` relative to `cnn/`; create `data/` yourself, it is not tracked).
All of the csv files are also set to be exported to this folder.
* Python packages: `librosa`, `numpy`, `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, `tensorflow`, `keras`.
 
* Jupyter Notebooks
  * Data Gathering
  * Data Cleaning
  * Exploratory Data Analysis
  * Convolutional Neural Network
 

* Confusion Matrix

![Confusion Matrix for CNN](./image/confusion-matrix-dl.png)

* F1-score of CNN
```bash
              precision    recall  f1-score   support

   classical       0.84      0.80      0.82        20
      hiphop       0.83      0.95      0.88        20
        jazz       0.77      0.85      0.81        20
       metal       1.00      0.95      0.97        20
         pop       0.88      0.70      0.78        20
        rock       0.81      0.85      0.83        20

    accuracy                           0.85       120
   macro avg       0.85      0.85      0.85       120
weighted avg       0.85      0.85      0.85       120
```



## License

Apache License 2.0 (see [LICENSE](LICENSE)).

## Reference

* [Building Machine Learning Systems with Python](http://totoharyanto.staff.ipb.ac.id/files/2012/10/Building-Machine-Learning-Systems-with-Python-Richert-Coelho.pdf)
  * ISBN 978-1-78216-140-0 (290 pages)
  * Author: Willi Richert and Luis Pedro Coelho
  * Publisher: PACKT Publishing (www.packpub.com)
  * Date: Feb-15-2013

  
* [Music Genre Classification using Masked Conditional Neural Networks](https://paperswithcode.com/paper/music-genre-classification-using-masked)
  * Date: Feb-18-2018 
  * Author: Fady Medhat, David Chesmore, John Robinson
  * Network model: MCNN


* [Music genre classification using machine learning technique](https://www.groundai.com/project/music-genre-classification-using-machine-learning-techniques/1)
  * Date: Apr-03-2018
  * Network model: VGG-16


* [Music genre classification with CNN](https://github.com/Ritesh313/Music-genre-classificartion/tree/master/MusicGenre)
  * Date: Jan-12-2020
  * Network model: Densenet, Efficientnet
    

  
