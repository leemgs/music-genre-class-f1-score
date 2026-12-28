"""Convert .au files to .wav using sox.

Usage: python convert-to-wav.py path_dir_1 path_dir_2 ...

Only successfully converted .au files are deleted. Existing WAV files
are not overwritten; retain a backup before running the converter.
"""

import os
import subprocess
import sys
import tempfile


def convert_directory(directory):
    for name in sorted(os.listdir(directory)):
        source = os.path.abspath(os.path.join(directory, name))
        if not os.path.isfile(source) or not name.lower().endswith(".au"):
            continue
        target = os.path.splitext(source)[0] + ".wav"
        if os.path.lexists(target):
            raise FileExistsError(target)
        fd, temporary = tempfile.mkstemp(suffix=".wav", dir=directory)
        os.close(fd)
        try:
            subprocess.run(["sox", source, temporary], check=True)
            if not os.path.getsize(temporary):
                raise RuntimeError("sox produced an empty output: " + source)
            os.link(temporary, target)
            os.remove(source)
        finally:
            os.remove(temporary)


if __name__ == "__main__":
    for directory in sys.argv[1:]:
        convert_directory(directory)
    print("Conversion complete. Check respective directories.")
