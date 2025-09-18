# KG-PDLF: Knowledge Graph-based Pairwise Difference Learning Framework

This repository provides the complete implementation and data resources for the paper  
**“Network-wide Urban Traffic Flow Estimation on Unobserved Roads with a Knowledge Graph-based Pairwise Difference Learning Framework.”**

It is organized into two main components:

1. **`KGPDLF_code`** – Implementation of the KG-PDLF.  
2. **`Data_resource`** – Required datasets, pre-trained models, and additional refined data for extended research.

> 💡 **Note:** Set **`KGPDLF_code`** as the project root before running any scripts.

## 🚀 1. Quick Start for Reproduction 

To help you quickly reproduce our research results and findings, we provide pre-trained Urban Traffic Context Knowledge Graph (UTCKG) embedding models trained with ConvE. With them, you can rapidly reproduce the results from our paper by following the simple steps below:

### Step 1: Environment Setup
Ensure you have Python installed (version >= 3.8 is recommended). You can quickly install all dependencies using `pip`:

```bash
pip install -r requirements.txt
```

### Step 2: Configure Data and Pre-trained Models 
Copy the necessary data and model files into the code directory:
1. Copy (or move) the entire directory of `Data_resource/data` to `KGPDLF_code/`.
2. Copy (or move) all files in `Data_resource/ConvE_data/` to `KGPDLF_code/ConvE/`.

### Step 3: Run the Model
You can now run the main script to start model training and evaluation.

```bash
# Run with default city (Paris)
python main.py

# Run with Paris dataset
python main.py --city Paris

# Run with Torino dataset
python main.py --dataset Torino
```

> 📝 **Notes**:
>
> * Model and training parameters for different cities are defined in `./utils/config_utils.py`. You can reproduce the paper's results using the default parameters or modify them to explore performance with different configurations.
> * Modify the `miss_rate` and `random_seed` parameters to adjust the proportion and specific instances of unobserved roads.
> * Since we provide pre-trained models, you do not need to retrain the ConvE model and configure its environment.
> 
<!-- Model parameters, training parameters, and missing rates for different cities are specified in `./utils/config_utils.py`. The results presented in the paper can be reproduced using the default training and model parameters. Modifying these allows for exploring diverse parameter performance. Adjusting the missing rate (`miss_rate`) and random seed (`random_seed`) can change the proportion of missing detectors (or roads) and the specific missing cases, respectively. -->

## 🛠️ 2. Advanced Usage: Train a Custom UTCKG Embedding Model

If you wish to train the UTCKG embedding model independently for more flexible or in-depth exploration, we have also provided the complete data to support this.

The `Data_resource\additional_data\{city}\UTCKG_Triples` directory contains the full UTCKG triple data for both Paris and Torino. You can use this data to train a custom embedding model with ConvE or any other knowledge graph embedding algorithm.


As for the implementation of ConvE, you can choose either the original codebase (`https://github.com/TimDettmers/ConvE`) or a lightweight implementation of ConvE provided by this project following the steps below. 

⚠️ **Attention**: Please ensure you have configured all required dependencies for ConvE (refer to its original codebase).



### Step 1: Prepare the Triple Data
Process the triplet data from `Data_resource\additional_data\{city}\UTCKG_Triples` to generate `train.txt`, `test.txt`, and `valid.txt` files and put them under `KGPDLF_code\convE\data`. In this step, you can control the used triple types and their scales.

### Step 2: Data Preprocessing
```bash
# Data Preprocessing
python ./ConvE/wrangle_KG.py {city} # e.g., Paris or Torino
```

### Step 3: Train the ConvE Model
```bash
# Execute ConvE with default parameters
python ./ConvE/main.py --data {city} # e.g., Paris or Torino
```
### Step 4: Update Model Paths

Verify that the paths for ConvE model files (vocabulary, configuration, pre-trained model) in `./utils/config_utils.py` correctly point to your newly trained model.

## 3. Adapting to New Datasets

To apply this framework to a new city or dataset, prepare the required data and update the relevant paths and parameters in  
`./utils/config_utils.py`.

Configure the following items:

- **Data & Model Paths**  
  Set the locations of all input data and model files.  
  - For ConvE model files, follow the instructions in **Section 2**.  
  - Prepare traffic-flow data (`.pt`) and detector-entity files (`.csv`) that match the format used for the Paris and Torino datasets.  
  - Update the paths in `config_utils.py` to point to these new files.

- **Training / Data-Processing / Model Parameters**  
  Adjust hyperparameters (e.g., learning rate, batch size, graph settings) to optimize performance for the new dataset.

- **Output Settings**  
  Specify where to save model checkpoints and evaluation results.  
  These defaults usually work as-is, but you may change them if you prefer a different directory structure.



## 📜Citation

If you use this code or dataset in your research, please acknowledge our work as follows:

> **Network-wide Urban Traffic Flow Estimation on Unobserved Roads with a Knowledge Graph-based Pairwise Difference Learning Framework**  
> (A formal BibTeX entry will be provided once the paper is published.)

Please note that the traffic flow data we provide is refined from the UTD19 datasets. Therefore, if you use the opened traffic flow data, please also cite the research paper titled "Understanding traffic capacity of urban networks":

```bibtex
@article{loder2019understanding,
  title={Understanding traffic capacity of urban networks},
  author={Loder, Allister and Amb{\"u}hl, Lukas and Menendez, Monica and Axhausen, Kay W},
  journal={Scientific reports},
  volume={9},
  number={1},
  pages={16283},
  year={2019},
  publisher={Nature Publishing Group UK London}
}
```


