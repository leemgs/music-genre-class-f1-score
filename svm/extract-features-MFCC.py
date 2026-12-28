"""Script extracts the MFCC from the dataset and makes frequency "prints" of all .wav files passed as input.

IN: Paths to directories consisting of .wav files.
OUT: Saved .ceps.npy files for respective .wav files in input directories.

Run instructions:
$ python extract-features-MFCC.py train_dir_path_1 train_dir_path_2 ... train_dir_path_N

Where train_dir_path_i consists of .wav files.

NOTE:
1. Relative and absolute directory paths are supported.
"""

# from scikits.talkbox.features import mfcc 

from python_speech_features import mfcc

import scipy.io.wavfile
import numpy as np 
import sys
import os

# Given a wavfile, computes mfcc and saves mfcc data
def create_ceps(wavfile):

	sampling_rate, song_array = scipy.io.wavfile.read(wavfile)
	print(sampling_rate)
	if song_array.ndim > 1:
		song_array = song_array.astype(float).mean(axis=1)
	ceps = mfcc(song_array, samplerate=sampling_rate)
	print(ceps.shape)
	bad_indices = np.where(np.isnan(ceps))
	b = np.where(np.isinf(ceps))
	ceps[bad_indices] = 0
	ceps[b] = 0
	write_ceps(ceps, wavfile)


# Saves mfcc data 
def write_ceps(ceps, wavfile):
	base_wav, ext = os.path.splitext(wavfile)
	data_wav = base_wav + ".ceps"
	np.save(data_wav, ceps)


def main():
	train_dirs = sys.argv[1:]
	for train_dir in train_dirs:
		for name in sorted(os.listdir(train_dir)):
			wavfile = os.path.join(train_dir, name)
			if os.path.isfile(wavfile) and name.lower().endswith(".wav"):
				create_ceps(wavfile)


if __name__ == "__main__":
	main()
