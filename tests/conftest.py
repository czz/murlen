import os
import sys

# make the `murlen` package importable (the directory above)
sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.dirname(os.path.abspath(__file__)))))
