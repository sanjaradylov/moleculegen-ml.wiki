# MoleculeGen-ML Wiki
MoleculeGen-ML is a Python package to perform *de novo* drug design using generative language models.

## Installation
The installation process is described in [the main page](https://github.com/sanjaradylov/moleculegen-ml#installation). The package uses `mxnet` backend and its `gluon` API to build neural networks.

## Introduction
This wiki describes the means of preprocessing molecules, learning molecular language models, and generating novel molecule libraries. The objective is to simulate the framework introduced in paper *Segler et al. Generating Focused Molecule Libraries for Drug Discovery with Recurrent Neural Networks* (https://arxiv.org/pdf/1701.01329.pdf).

In *de novo* drug design, we seek to generate novel focused molecule libraries, which are active toward a particular set of biological targets. We aim to create generative statistical models for molecular data that can capture the distributions of molecular compounds and generate a new set of valid compounds expected to be active toward the targets.
One way to accomplish this is to use **transfer learning** as follows:

1. Build a generative model to fit with a large set of diverse molecules and predict new molecules.
2. Perform fine-tuning, i.e. re-train the model on a smaller data set of molecules active toward the targets.

## Methods
Here we describe the machine learning methods adapted for use in drug design. For demonstration purposes, we use a small data set of
*SMILES* strings of compounds (for bigger data sets, please refer to our [scripts](https://github.com/sanjaradylov/moleculegen-ml/tree/master/scripts) and [queries](https://github.com/sanjaradylov/moleculegen-ml/tree/master/data/queries) or search for alternatives). We demonstrate how to implement the first stage.

### Data
The main paper introduces a statistical language model for a molecular data set. Accordingly, a molecule is represented as a SMILES string. First, let's create a data set of SMILES strings:
```python
>>> smiles_strings = (
    'N#N\n'
    'CN=C=O\n'
    '[Cu+2].[O-]S(=O)(=O)[O-]\n'
    'CN1CCC[C@H]1c2cccnc2\n'
    'O1C=C[C@H]([C@H]1O2)c3c2cc(OC)c4c3OC(=O)C5=C4CCC(=O)5\n'
    'OC[C@@H](O1)[C@@H](O)[C@H](O)[C@@H](O)[C@@H](O)1\n'
    'OC[C@@H](O1)[C@@H](O)[C@H](O)[C@@H]2[C@@H]1c3c(O)c(OC)c(O)cc3C(=O)O2\n'
    'CC[C@H](O1)CC[C@@]12CCCO2\n'
    'CC(C)[C@@]12C[C@@H]1[C@@H](C)C(=O)C2\n'
    'OCCc1c(C)[n+](cs1)Cc2cnc(C)nc2N\n'
    'CC(=O)NCCC1=CNc2c1cc(OC)cc2\n'
    'CCc1c[n+]2ccc3c4ccccc4[nH]c3c2cc1'
)
>>> file_name = 'test_data.txt'
>>> with open(file_name, mode='w', encoding='ascii') as file_handler:
...     file_handler.write(smiles_strings)
```

Next, we create a data set with `moleculegen.data.SMILESDataset`, which stores the list of SMILES strings prescribed with the beginning-of-SMILES token `'{'` and the end-of-SMILES token `'}'`:
```python
>>> import moleculegen as mg
>>> dataset = mg.data.SMILESDataset(file_name)
>>> print('\n'.join(dataset[0:3]))
{N#N}
{CN=C=O}
{[Cu+2].[O-]S(=O)(=O)[O-]}
```
`SMILESDataset` instances are subscriptable and iterable, and every item in the dataset is a raw SMILES string. Every SMILES string consists of *tokens*. A token represents an atom (`'Br'`, `'I'`, etc.), non-atom substance (`'('`, `'+'`, etc.), subcompound (`'[nH]'`, etc.), or special character (`'{'`, `'}'`, `'_'`). The `moleculegen.Token` class describes all the available tokens as well as methods to manipulate them and *tokenize* SMILES strings.

```python
>>> mg.Token.tokenize('{CC[nH]NC}')  # Return the list of tokens.
['{', 'C', 'C', '[nH]', 'N', 'C', '}']
```

Now we know how to load and tokenize datasets for language models. But we need to get a measurable data for calculations as our models cannot directly process texts. For this purpose, we create a `moleculegen.data.SMILESVocabulary` instance. It first tokenizes our data, then creates a token-to-ID and ID-to-token mappings and token frequency statistics.

```python
>>> vocabulary = mg.data.SMILESVocabulary(dataset=dataset, need_corpus=True)
>>> vocabulary
SMILESVocabulary{ '_', '{', '}', '1', '[C@H]', '4', 's', 'O', '=', 'c', '2', ... }
```

The `corpus` attribute refers to the IDs of all the tokens in the data. To load and save the corpus, we passed `need_corpus=True`. This corpus will be passed into batch samplers to train our models.

```python
>>> vocabulary.corpus[0]
[1, 26, 23, 26, 2]
>>> ''.join(vocabulary.get_tokens(vocabulary.corpus[0])) == dataset[0]
True
>>> vocabulary.idx_to_token[:-10]
['.', 'C', '(', '@@', '#', '3', '[nH]', 'N', 'n', 'Cu']
>>> vocabulary.token_to_idx['_'] == 0
True
```

During fine-tuning, we will also have a separate data, so we need to transform it into a corpus too. We can use the `get_token_id_corpus` method of `vocabulary`. Also, note that four attributes of `SMILESVocabulary` instances, `token_freqs`, `token_to_idx`, `idx_to_token`, and `corpus`, can be serialized if you specify the `save_to_pickle` parameter during initialization. To load a pickle next time, specify the `load_from_pickle` parameter.

Next, we should create a data loader that can sample mini-batches to pass into the model. We have at least two options: `moleculegen.data.SMILESBatchSampler` and `moleculegen.data.SMILESBatchColumnSampler`. We will use the first one. Its API is very similar to the Gluon's batch sampler API, so we need to pass a sequence sampler and a batch size as formal parameters. Our sequence sampler implementation is `moleculegen.data.SMILESConsecutiveSampler`. It divides token IDs into subsequences of length `n_steps` and pads the padding token `'_'` if the last subsequence of a SMILES string is of length less than `n_steps`:
```python
>>> sequence_sampler = mg.data.SMILESConsecutiveSampler(corpus=vocabulary.corpus, n_steps=16, shuffle=False)
>>> sample = next(iter(sequence_sampler))
>>> sample.inputs, sample.outputs
([1, 26, 23, 26, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
 [26, 23, 26, 2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0])
>>> sample.valid_length == 4
```

As you can see, the sampler generates samples of type `SMILESConsecutiveSampler.Sample`, which have `inputs`, `outputs`, and `valid_length` attributes.

Now, let's create a batch sampler:
```python
>>> batch_sampler = mg.data.SMILESBatchSampler(sampler=sequence_sampler, batch_size=4)
>>> len(batch_sampler)
6
```

So, this batch sampler will generate 6 mini-batches of samples of size 4 very similar to the demonstrated sample above.

Now we are ready to introduce our language model.

### Model
Let *S* be a molecule represented as a SMILES string, which contains *T* symbols (tokens) from a SMILES vocabulary. Then according to a **parametric language model**, the probability of *S* is

![P] 

**Autoregressive models**, particularly **recurrent neural networks**, are a good choice for this setup.
In moleculegen, we introduce a **SMILES encoder-decoder** neural network comprising three blocks: *embedding*, *encoder*, *decoder*. The encoder-decoder for training is `moleculegen.estimation.SMILESEncoderDecoder`. It has a number of formal parameters (see docs), which can also be loaded from a configuration file using the `from_config` class method, but the main parameter is `vocab_size`. Obviously, we specify the dimension of `vocabulary` here:

```python
>>> model = mg.estimation.SMILESEncoderDecoder(len(vocabulary))
>>> model
SMILESEncoderDecoder(
  (_embedding): Embedding(29 -> 4, float32)
  (_encoder): LSTM(None -> 64, TNC)
  (_decoder): Dense(None -> 29, linear)
)
```

To run model training, we need an optimization method and a loss function. Optionally, we can pass a list of callbacks from the `moleculegen.callback` subpackage:
```python
>>> import mxnet as mx
>>> mx.npx.set_np()  # We use deepnumpy instead of mxnet nd.
>>> optimizer = mx.optimizer.Adam(learning_rate=0.1)
>>> loss_fn = mx.gluon.loss.SoftmaxCELoss()
>>> model.fit(batch_sampler, optimizer, loss_fn, n_epochs=5, callbacks=[mg.callback.ProgressBar()])
Epoch 1 [✓✓✓✓✓✓] Batch 6/6, Loss 2.256, 0.003 sec/batch
Time 0:00:01, Mean loss: 2.209 (+/-0.378)
Epoch 2 [✓✓✓✓✓✓] Batch 6/6, Loss 1.961, 0.003 sec/batch
Time 0:00:01, Mean loss: 1.861 (+/-0.293)
Epoch 3 [✓✓✓✓✓✓] Batch 6/6, Loss 1.626, 0.003 sec/batch
Time 0:00:01, Mean loss: 1.622 (+/-0.261)
Epoch 4 [✓✓✓✓✓✓] Batch 6/6, Loss 1.531, 0.003 sec/batch
Time 0:00:01, Mean loss: 1.448 (+/-0.219)
Epoch 5 [✓✓✓✓✓✓] Batch 6/6, Loss 1.320, 0.004 sec/batch
Time 0:00:01, Mean loss: 1.222 (+/-0.254)
```

Since `SMILESEncoderDecoder` inherits from the Gluon's `HybridBlock`, you are free to utilize any of its methods, including parameter saving/loading.

Finally, we can sample new SMILES strings with the `moleculegen.generation.GreedySearch` functor (see docs for the description of formal parameters):
```python
>>> predictor = mg.generation.GreedySearch()
>>> states = model.begin_state(batch_size=1)
>>> predictor(model, states, vocabulary)  # Generate a new SMILES string.
[Cu+]-](1)1CC[C@@H](=O)c(O)2
```

## Further Information
For more information about moleculegen, refer to the source code of the package, in which every API is documented. Also, follow the [Projects](https://github.com/sanjaradylov/moleculegen-ml/projects) of moleculegen to see what issues/requests/enhancements we are working on.

[P]: http://chart.apis.google.com/chart?cht=tx&chl=P_{\theta}(S)=\prod_{t=1}^{T}P_{\theta}(s_t|s_{t-1},\dots,s_1)