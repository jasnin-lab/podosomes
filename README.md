# Layered helical order reveals assembly states in podosome actin networks

This repository contains the code used for the analysis of the 
paper "Layered helical order reveals assembly states in podosome actin networks".

In order to run our code, you first need to clone this repo by running

~~~
git clone https://github.com/jasnin-lab/podosomes.git
~~~

## Age analysis

Once you have cloned the repository into your machine and assuming you are 
in the folder where the cloning took place, you can create a local environment
using the requirements.txt by running

~~~
python -m venv .venv
source .venv/bin/activate
pip install -r age_analysis/requirements.txt
~~~

Now, to move to the folder where all the code is located you can run
~~~
cd podosome/age_analysis
~~~

Finally, to compute all the intermediate steps that you need for analysing 
the layers and their properties, it is enough to run 

~~~
python3 run.py path/to/your/segmentations/parent/folder
~~~

This will assume that your segmentation are .nii.gz files and will create the
necessary folders to store the tangents, clusters, and extended clusters
that you will need to measure the layers.

Keep in mind that this will just retrieve the information. You will need to add the
necessary lines if you want to print the information or perform further analysis.

If you would like to generate your segmentations the same way we did for this paper, you can
check our [Actinseg](https://github.com/jasnin-lab/actinseg.git) tool out!
