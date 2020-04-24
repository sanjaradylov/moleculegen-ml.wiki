# MoleculeGen-ML Wiki
MoleculeGen-ML is a Python package to perform *de novo* drug design using generative language models.

## Installation
The installation process is described in [the main page](https://github.com/sanjaradylov/moleculegen-ml#installation).

## Introduction
This wiki describes the means of preprocessing molecules, learning molecular language models, and generating novel molecule libraries. The objective is to simulate the framework introduced in paper *Segler et al. Generating Focused Molecule Libraries for Drug Discovery with Recurrent Neural Networks* (https://arxiv.org/pdf/1701.01329.pdf).

In *de novo* drug design, we seek to generate novel focused molecule libraries, which are active toward a particular set of biological targets. We aim to create generative statistical models for molecular data that can capture the distributions of molecular compounds and generate a new set of valid compounds expected to be active toward the targets.
One way to accomplish this is to use **transfer learning** as follows:

1. Build a generative model to fit with a large set of diverse molecules and predict new molecules.
2. Perform fine-tuning, i.e. re-train the model on a smaller data set of molecules active toward the targets.

Currently, the project is two-stage ([Stage 1](https://github.com/sanjaradylov/moleculegen-ml/projects/1) and
[Stage 2](https://github.com/sanjaradylov/moleculegen-ml/projects/2)), which directly follows the framework described above. However, there are theoretical and implementation problems being investigated (see [Issues](https://github.com/sanjaradylov/moleculegen-ml/issues)), and besides the author himself is not a domain expert, so the project is prone to changes.

## Methods
Here we describe machine learning methods adapted for use in drug design. We load data using
[`TempSMILESFile`](https://github.com/sanjaradylov/moleculegen-ml/blob/master/moleculegen/tests/utils.py#L26)
from the utility objects
implemented in [moleculegen/tests/utils.py](https://github.com/sanjaradylov/moleculegen-ml/blob/master/moleculegen/tests/utils.py).

### Data
The main paper introduces a statistical language model for a molecular data set. Accordingly, a molecule is represented as a **SMILES** string. To transform the data into a measurable sample, we use either an **embedding layer** or **one-hot encoding**.

First, let's create a data set with [`SMILESDataset`](https://github.com/sanjaradylov/moleculegen-ml/blob/master/moleculegen/data.py#L23):
```python
>>> from moleculegen import SMILESDataset
>>> from moleculegen.tests.utils import TempSMILESFile
>>> with TempSMILESFile() as temp_file:
...     dataset = SMILESDataset(temp_file.file_handler.name)
...     print('\n'.join(dataset[0:3]))
{N#N}
{CN=C=O}
{[Cu+2].[O-]S(=O)(=O)[O-]}
```
Here tokens `{` and `}` indicate the beginning and the end of a SMILES string respectively. Other tokens such as `Cu`, `0`, `=`, etc. belong to our SMILES vocabulary, which is described below.

In `dataset`, we store all the molecules in a raw SMILES representation. But a measurable set of molecules is obtained by first creating a [`Vocabulary`](https://github.com/sanjaradylov/moleculegen-ml/blob/master/moleculegen/vocab.py#L29). `Vocabulary` is a class that stores various statistics gained from the data. It stores a (sub)set of unique tokens from [`Token`](https://github.com/sanjaradylov/moleculegen-ml/blob/master/moleculegen/base.py#L16) API, which are converted into IDs, and provides API for token-to-id and id-to-token conversion. Let's create a vocabulary using our `dataset` as well as save a corpus of token IDs (set `need_corpus=True` in `Vocabulary`).

```python
>>> from moleculegen import Vocabulary
>>> vocab = Vocabulary(dataset=dataset, need_corpus=True)
>>> vocab.idx_to_token[-3:]  # Stores the set of unique tokens arranged by IDs.
['n', '(', '1']
```

The `corpus` attribute refers to the IDs of all the tokens in the data:

```python
>>> vocab.corpus[0], vocab.corpus[1]
([2, 20, 23, 20, 3], [2, 9, 20, 13, 9, 13, 22, 3])
>>> # Convert the IDs back to tokens.
>>> vocab.get_tokens(vocab.corpus[0]), vocab.get_tokens(vocab.corpus[1])
(['{', 'N', '#', 'N', '}'], ['{', 'C', 'N', '=', 'C', '=', 'O', '}'])
```

Next, we should create a data loader that can sample mini-batches to pass into the model. We use
[`SMILESDataloader`](https://github.com/sanjaradylov/moleculegen-ml/blob/master/moleculegen/data.py#L89):

```python
>>> from moleculegen import SMILESDataLoader
>>> dataloader = SMILESDataLoader(batch_size=2, n_steps=4, vocab=vocab)
>>> mini_batch = next(iter(dataloader))
>>> print(mini_batch.__doc__)
Named tuple that stores mini-batch items.
    Attributes
    ----------
    x : mxnet.np.ndarray
        Input sample.
    y : mxnet.np.ndarray
        Output sample.
    v_x : mxnet.np.ndarray
        Valid lengths for input sample.
    v_y : mxnet.np.ndarray
        Valid lengths for output sample.
    s : bool
        Whether to (re-)initialize state or not.
```

`dataloader` iterates over mini-batches, sampling objects of type
[`Batch`](https://github.com/sanjaradylov/moleculegen-ml/blob/master/moleculegen/base.py#L164),
which stores input samples (`x`), output samples (`y`), valid lengths of samples (`v_x` and `v_y`), and a flag that
indicates the model state initialization (`s`).

Now we are ready to initialize our language model.

### Model
Let *S* be a molecule represented as a SMILES string, which contains *T* symbols (tokens) from a SMILES vocabulary. Then according to a parametric language model, the probability of *S* is

![P] 

**Autoregressive models**, particularly **recurrent neural networks**, are a good choice for this setup.
[`SMILESRNNModel`](https://github.com/sanjaradylov/moleculegen-ml/blob/master/moleculegen/model.py#L77)
defines a deep neural network comprising embedding, recurrent, and dense layers. We are free to use any embedding, recurrent, and sequential dense layers from [Gluon](https://mxnet.incubator.apache.org/api/python/docs/api/gluon/index.html).
Also, [`OneHotEncoder`](https://github.com/sanjaradylov/moleculegen-ml/blob/master/moleculegen/model.py#L51)
can be passed as an embedding layer.

```python
>>> from mxnet import gluon
>>> from moleculegen import OneHotEncoder, SMILESRNNModel
>>> embedding = OneHotEncoder(len(vocab))
>>> rnn = gluon.rnn.LSTM(hidden_size=32)
>>> dense = gluon.nn.Dense(len(vocab))
>>> # Declare a model.
>>> model = SMILESRNNModel(embedding, rnn, dense)
>>> # Initialize the parameters of the model.
>>> model.initialize()
>>> # Initialize the state of the model.
>>> state = model.begin_state(batch_size=dataloader.batch_size)
```

The full training and generation processes are implemented in
[run.py](https://github.com/sanjaradylov/moleculegen-ml/blob/master/run.py).

## Issues
The project is in development stage since there are unresolved issues within Stage 1. They are described in
[Issues](https://github.com/sanjaradylov/moleculegen-ml/issues) and in *In progress* cards of
[Stage 1](https://github.com/sanjaradylov/moleculegen-ml/projects/1). However, careful fine-tuning of hyperparameters of `model` including the number of epochs, learning rate, batch size, hidden units of RNN might still provide satisfactory results. For more information, refer to
[run.py](https://github.com/sanjaradylov/moleculegen-ml/blob/master/run.py)'s documentation or print help message in a command line:
```bash
$ python3 run.py --help
```

[P]: http://chart.apis.google.com/chart?cht=tx&chl=P_{\theta}(S)=\prod_{t=1}^{T}P_{\theta}(s_t|s_{t-1},\dots,s_1)