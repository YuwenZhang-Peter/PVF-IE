#!/bin/bash

if ls /home/yzhang/Data+X/evaluation/*.py 1> /dev/null 2>&1; then
    for python_file in /home/yzhang/Data+X/evaluation/*.py; do
        nohup python3 "$python_file" > "${python_file%.py}.log" 2>&1 &
    done
else
    echo "No Python files found in the directory."
fi