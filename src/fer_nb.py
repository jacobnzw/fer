import marimo

__generated_with = "0.17.2"
app = marimo.App(width="medium")


@app.cell
def _():
    # magic command not supported in marimo; please file an issue to add support
    # %load_ext autoreload
    # '%autoreload 2' command supported automatically in marimo
    import os, sys
    os.environ['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
    return


@app.cell
def _():
    from functools import partial

    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    from tqdm.auto import tqdm
    from einops import rearrange, repeat

    import jax
    import jax.numpy as jnp

    from cppn import CPPN, FlattenCPPNParameters
    import util

    from pathlib import Path

    DATA_DIR = Path('data')
    GENE_DIR = Path('picbreeder_genomes')
    return (
        CPPN,
        DATA_DIR,
        FlattenCPPNParameters,
        jax,
        jnp,
        np,
        partial,
        pd,
        plt,
        rearrange,
        repeat,
        tqdm,
        util,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## Preprocessing the Picbreeder Genomes

    Run these commands to preprocess the genomes from Picbreeder.
    This involves loading the raw genome data, interpreting it as a NEAT computation graph, and then layerizing it into an Flax (Jax) MLP, as described in the paper.
    Layerization means porting it into a dense MLP format, ameniable to SGD

    NOTE: you do not have to run this if you don't want to, we have already put the data in this repo.
    """
    )
    return


app._unparsable_cell(
    r"""
    ! python process_pb.py --zip_path=\"../picbreeder_genomes/skull.zip\"  --save_dir=\"../data/picbreeder_skull\"
    ! python process_pb.py --zip_path=\"../picbreeder_genomes/butterfly.zip\"  --save_dir=\"../data/picbreeder_butterfly\"
    ! python process_pb.py --zip_path=\"../picbreeder_genomes/apple.zip\"  --save_dir=\"../data/picbreeder_apple\"
    """,
    name="_"
)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""Great! Let's take a look at the outputs of the CPPNs.""")
    return


@app.cell
def _(CPPN, DATA_DIR, FlattenCPPNParameters, np, plt, util):
    plt.figure(figsize=(20, 5), dpi=75)
    iplt = 0
    for genome in ['skull', 'butterfly', 'apple']:
        iplt = iplt + 1
        plt.subplot(1, 3, iplt)
        save_dir = DATA_DIR / f'picbreeder_{genome}'
        arch_ = util.load_pkl(save_dir, 'arch')
        print(f'genome: {genome}, arch: {arch_}')
        params = util.load_pkl(save_dir, 'params')
        cppn = FlattenCPPNParameters(CPPN(arch_))
        img = np.array(cppn.generate_image(params, img_size=512))
        plt.imshow(img)
        plt.xticks([])
        plt.yticks([])
        plt.grid(False)
        plt.title(f'Picbreeder {genome.capitalize()} CPPN Output', fontsize=18)
        for spine in plt.gca().spines.values():
            spine.set_edgecolor('black')
            spine.set_linewidth(2)
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    ## Training SGD CPPNs to Copy Behavior

    Now, run these commands to run SGD on CPPNs with the same architecture to mimic the output behavior.
    We are training to match the Picbreeder output images using an MSE loss.

    NOTE: you do not have to run this if you don't want to, we have already put the data in this repo.
    """
    )
    return


app._unparsable_cell(
    r"""
    ! python train_sgd.py --seed=2 --save_dir=\"../data/sgd_skull\" --arch=\"12;cache:15,gaussian:4,identity:2,sin:1\" --img_file=\"../data/picbreeder_skull/img.png\" --n_iters=100000 --lr=0.003 
    ! python train_sgd.py --seed=0 --save_dir=\"../data/sgd_butterfly\" --arch=\"16;cache:17,gaussian:4,sigmoid:1,sin:1\" --img_file=\"../data/picbreeder_butterfly/img.png\" --n_iters=100000 --lr=0.003 
    ! python train_sgd.py --seed=0 --save_dir=\"../data/sgd_apple\" --arch=\"33;cache:28,gaussian:3,sigmoid:5,sin:2\" --img_file=\"../data/picbreeder_apple/img.png\" --n_iters=100000 --lr=0.0003 # needs lower lr
    """,
    name="_"
)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""Let's take a look at the loss curves!""")
    return


@app.cell
def _(DATA_DIR, pd, plt, util):
    plt.figure(figsize=(20, 5), dpi=75)
    iplt_1 = 0
    for genome_1 in ['skull', 'butterfly', 'apple']:
        iplt_1 = iplt_1 + 1
        plt.subplot(1, 3, iplt_1)
    
        save_dir_1 = DATA_DIR / f'sgd_{genome_1}'
        losses = util.load_pkl(save_dir_1, 'losses')
    
        plt.plot(losses, c='darkred', alpha=0.5)
        losses_smoothed = pd.Series(losses).ewm(span=10000).mean()
        plt.plot(losses_smoothed, c='darkred')
        plt.yscale('log')
        plt.title(f'SGD {genome_1.capitalize()} Loss', fontsize=18)
        plt.xlabel('SGD Iterations', fontsize=16)
        plt.ylabel('Loss', fontsize=16)
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""Looks good! Now, let's take a look at the outputs of the SGD CPPNs.""")
    return


@app.cell
def _(CPPN, DATA_DIR, FlattenCPPNParameters, np, plt, util):
    plt.figure(figsize=(20, 5), dpi=75)
    iplt_2 = 0
    for genome_2 in ['skull', 'butterfly', 'apple']:
        iplt_2 = iplt_2 + 1
        plt.subplot(1, 3, iplt_2)
        save_dir_2 = DATA_DIR / f'sgd_{genome_2}'
        arch__1 = util.load_pkl(save_dir_2, 'arch')
        params_1 = util.load_pkl(save_dir_2, 'params')
        cppn_1 = FlattenCPPNParameters(CPPN(arch__1))
        img_1 = np.array(cppn_1.generate_image(params_1, img_size=512))
        plt.imshow(img_1)
        plt.xticks([])
        plt.yticks([])
        plt.grid(False)
        plt.title(f'SGD {genome_2.capitalize()} CPPN Output', fontsize=18)
        for spine_1 in plt.gca().spines.values():
            spine_1.set_edgecolor('black')
            spine_1.set_linewidth(2)
    plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    The images look amazing - they match the picbreeder outputs perfectly! 
    Now, let's move onto visualizing the internal representations!

    # Intermediate Representations Feature Maps

    Here we will visualize the behavior of all of the neurons in the MLP.
    Since the inputs are x and y pixel coordinates (which form a grid), we can visualize all these points at a specific neuron/feature as an grid (image) as well.
    """
    )
    return


@app.cell
def _(jax, plt, rearrange, tqdm):
    def viz_feature_maps(features):
        max_features_per_layer = max(jax.tree.map(lambda x: x.shape[-1], features))
        n_layers = len(features)
        n_layers, max_features_per_layer
        fig, axs = plt.subplots(n_layers, max_features_per_layer, figsize=(6.5, n_layers/max_features_per_layer*6.5), dpi=150)

        for i in tqdm(range(n_layers)):
            layer_features = rearrange(features[i], "H W D -> D H W")
            for j in range(max_features_per_layer):
                plt.sca(axs[n_layers-1-i, j])
                if j >= len(layer_features):
                    plt.gca().set_visible(False)
                    continue
                fmap = layer_features[j]
                plt.imshow(fmap, cmap='bwr_r', vmin=-1.0, vmax=1.0); plt.xticks([]); plt.yticks([])
                if j==0 and i%2==0:
                    plt.ylabel(f"{i}", fontsize=8)
                if i==0:
                    plt.xlabel(["$x$", "$y$", "$d$", "$1$"][j], fontsize=8)
                if i==n_layers-1:
                    plt.title(["$h$", "$s$", "$v$", "$1$"][j], fontsize=8)
                for spine in plt.gca().spines.values():
                    spine.set_edgecolor('black')
                    spine.set_linewidth(.1)

        plt.subplots_adjust(left=0.06, right=1., bottom=0.05, top=0.95, wspace=0.15, hspace=0.15)
        plt.gcf().supylabel("Layer", fontsize=12, x=0.)
        plt.gcf().supxlabel("Neuron", fontsize=12, y=0.0)

        return plt.gcf()
    return (viz_feature_maps,)


@app.cell
def _(
    CPPN,
    DATA_DIR,
    FlattenCPPNParameters,
    jax,
    np,
    plt,
    util,
    viz_feature_maps,
):
    for genome_3 in ['skull', 'butterfly', 'apple']:
        for source in ['picbreeder', 'sgd']:
            save_dir_3 = DATA_DIR / f'{source}_{genome_3}'
            arch__2 = util.load_pkl(save_dir_3, 'arch')
            params_2 = util.load_pkl(save_dir_3, 'params')
            cppn_2 = FlattenCPPNParameters(CPPN(arch__2))
            img_2, features = cppn_2.generate_image(params_2, img_size=128, return_features=True)
            features = jax.tree.map(lambda x: np.array(x), features)
            fig = viz_feature_maps(features)
            plt.suptitle(f'Feature Maps for {source.capitalize()} {genome_3.capitalize()}', fontsize=14)
            plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    Notice that although the Picbreeder and SGD CPPNs have the same output behavior, their internal representations are extremely different.
    Picbreeder representation is **Unified and Factored** while the SGD representation is **Fractured and Entangled**.
    """
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    # Weight Sweeps
    Here, we will sweep individual weights across a suite of values to see how that single weight affects the output image.
    Because the parameters of the network are flat vectors (thanks to FlattenCPPNParameters), this is pretty easy to do.

    Feel free to play around with different weight sweeps yourself for the Picbreeder and SGD CPPNs!
    """
    )
    return


@app.cell
def _(jax, jnp, partial, repeat):
    def sweep_weight(params, weight_id, cppn, img_size=256, center_weight=None, r=1, n=5):
        """
        Sweeps a single weight across a range of values.
        params: the parameters of the network as a flat vector
        weight_id: the index of the weight to sweep
        cppn: the CPPN object
        img_size: the size of the image to generate
        center_weight: center the sweep around this weight value, None for original weight value
        r: the distance to sweep the weight (-r, r)
        n: the number of samples to take between -r and r
        """
        assert (center_weight is None) or isinstance(center_weight, float)

        weight_sweep = jnp.linspace(-r, r, n)
        if isinstance(center_weight, float):
            weight_sweep = weight_sweep + center_weight
        else:
            weight_sweep = weight_sweep + params[weight_id]

        params_p = repeat(params, "p -> n p", n=n).at[:, weight_id].set(weight_sweep)
        # imgs = gen_img_fn(params_p)
        imgs = jax.vmap(partial(cppn.generate_image, img_size=img_size))(params_p)

        return imgs
    return (sweep_weight,)


@app.cell
def _(
    CPPN,
    DATA_DIR,
    FlattenCPPNParameters,
    np,
    partial,
    plt,
    rearrange,
    sweep_weight,
    util,
):
    source_1, genome_4 = ('picbreeder', 'skull')  # changing source to "sgd" will sweep the SGD CPPNs, try it
    save_dir_4 = DATA_DIR / f'{source_1}_{genome_4}'
    arch__3 = util.load_pkl(save_dir_4, 'arch')
    params_3 = util.load_pkl(save_dir_4, 'params')
    cppn_3 = FlattenCPPNParameters(CPPN(arch__3))
    sweep_weight_fn = partial(sweep_weight, cppn=cppn_3, img_size=256, center_weight=None, r=1, n=5)
    padding = 6
    for weight_id in [3579, 1709]:
        img_3 = np.array(sweep_weight_fn(params_3, weight_id))
        img_3 = np.pad(img_3, ((0, 0), (padding, 0), (padding, 0), (0, 0)), mode='constant', constant_values=0.0)
        img_3 = rearrange(img_3, 'N H W D -> H (N W) D')
        img_3 = np.pad(img_3, ((0, padding), (0, padding), (0, 0)), mode='constant', constant_values=0.0)
    
        plt.figure(figsize=(20, 5), dpi=50)
        plt.imshow(img_3)
        plt.xticks([])
        plt.yticks([])
        plt.grid(False)
        plt.title(f'Sweeping Weight ID: {weight_id}', fontsize=30)
        plt.show()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""Here is the code to replicate the original sweeps from the paper.""")
    return


@app.cell
def _():
    weight_sweep_data = {}

    weight_ids = [4371, 5009, 5097, 37]
    descriptions = ["Controls Mouth Opening", "Controls Eye Winking", "Controls Eye Width", "Controls Jaw Width"]
    weight_sweep_controls = [None, None, None, None]
    weight_sweep_data[("picbreeder", "skull")] = dict(weight_ids=weight_ids, descriptions=descriptions, weight_sweep_controls=weight_sweep_controls)

    weight_ids = [1587, 81, 46, 3185]
    descriptions = [" ", " ", " ", " "]
    weight_sweep_controls = [None, None, None, None]
    weight_sweep_data[("sgd", "skull")] = dict(weight_ids=weight_ids, descriptions=descriptions, weight_sweep_controls=weight_sweep_controls)


    weight_ids = [1949, 3702, 17, 133]
    descriptions = ["Controls Wing Area", "Controls Color", "Converts Butterfly to Fly", "Controls Vertical Shape"]
    weight_sweep_controls = [None, None, None, None]
    weight_sweep_data[("picbreeder", "butterfly")] = dict(weight_ids=weight_ids, descriptions=descriptions, weight_sweep_controls=weight_sweep_controls)

    weight_ids = [5603, 3796, 3848, 78 ]
    descriptions = [" ", " ", " ", " "]
    weight_sweep_controls = [None, None, None, None]
    weight_sweep_data[("sgd", "butterfly")] = dict(weight_ids=weight_ids, descriptions=descriptions, weight_sweep_controls=weight_sweep_controls)


    weight_ids = [42178, 4140, 34459, 17131]
    descriptions = ["Controls Stem Angle", "Controls Apple Size", "Cleans Background", "Removes Stem"]
    weight_sweep_controls = [(-1., 2.), None, None, None]
    weight_sweep_data[("picbreeder", "apple")] = dict(weight_ids=weight_ids, descriptions=descriptions, weight_sweep_controls=weight_sweep_controls)

    weight_ids = [37753, 135, 37721, 37809]
    descriptions = [" ", r"$\approx$ Controls Apple Size", r"$\approx$ Cleans Background", " "]
    weight_sweep_controls = [None, None, None, None]
    weight_sweep_data[("sgd", "apple")] = dict(weight_ids=weight_ids, descriptions=descriptions, weight_sweep_controls=weight_sweep_controls)
    return (weight_sweep_data,)


@app.cell
def _(
    CPPN,
    DATA_DIR,
    FlattenCPPNParameters,
    np,
    partial,
    plt,
    rearrange,
    sweep_weight,
    util,
    weight_sweep_data,
):
    for genome_5 in ['skull', 'butterfly', 'apple']:
        for source_2 in ['picbreeder', 'sgd']:
            save_dir_5 = DATA_DIR / f'{source_2}_{genome_5}'
            arch__4 = util.load_pkl(save_dir_5, 'arch')
            params_4 = util.load_pkl(save_dir_5, 'params')
            cppn_4 = FlattenCPPNParameters(CPPN(arch__4))
            data = weight_sweep_data[source_2, genome_5]  
            # sweep_weight_fn = partial(sweep_weight_random_direction, cppn=cppn, img_size=64, center_weight=None, r=1, n=5, ret="imgs")
            fig_1, axs = plt.subplots(4, 1, figsize=(10, 10), dpi=50)
            padding_1 = 6
            for iplt_3, (weight_id_1, controls, description) in enumerate(zip(data['weight_ids'], data['weight_sweep_controls'], data['descriptions'])):
                if controls is None:
                    sweep_weight_fn_1 = partial(sweep_weight, cppn=cppn_4, img_size=256, center_weight=None, r=1, n=5)
                else:
                    c, r = controls
                    sweep_weight_fn_1 = partial(sweep_weight, cppn=cppn_4, img_size=256, center_weight=c, r=r, n=5)
                img_4 = np.array(sweep_weight_fn_1(params_4, weight_id_1))
                img_4 = np.pad(img_4, ((0, 0), (padding_1, 0), (padding_1, 0), (0, 0)), mode='constant', constant_values=0.0)
                img_4 = rearrange(img_4, 'N H W D -> H (N W) D')
                img_4 = np.pad(img_4, ((0, padding_1), (0, padding_1), (0, 0)), mode='constant', constant_values=0.0)
                plt.sca(axs[iplt_3])
                plt.imshow(img_4)
                plt.xticks([])
                plt.yticks([])
                plt.grid(False)
                plt.title(f'{description}', fontsize=20)
                plt.ylabel(f'{weight_id_1}', fontsize=20)
                if iplt_3 == 3:
                    img_size_p = 256 + padding_1
                    plt.xticks([img_size_p * 0 + img_size_p / 2, img_size_p * 2 + img_size_p / 2, img_size_p * 4 + img_size_p / 2], ['$\\Delta w = -$1', '$\\Delta w = $0', '$\\Delta w = +$1'], fontsize=25)
            plt.gcf().supylabel('Weight ID', fontsize=30, x=0.03)
            plt.gcf().supxlabel('Sweeping Weight Value', fontsize=30)
            plt.suptitle(f'{source_2.capitalize()} {genome_5.capitalize()} Select weight sweeps', fontsize=35)
            plt.tight_layout()
            plt.show()  
            # plt.savefig(f"/home/akarsh_sakana_ai/spaghetti-data/figures/weight_sweeps_{pid}_{arch}.pdf", format="pdf", bbox_inches="tight", dpi=300)  # plt.close()
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(
        r"""
    Now let's do some sweeps which are agnostic to the basis of the feature's vector space, so we aren't assuming that the neuron basis is the only one that matters.
    See paper appendix for more details.
    """
    )
    return


@app.cell
def _(jax, jnp, np):
    def sweep_weight_random_direction(params, seed, cppn, img_size=256, center_weight=None, r=1, n=5):
        """
        Sweeps a column of the weight matrix in a random direction.
        The reason we do this is to create weight sweeps that are agnostic to any particular basis of the resulting feature's vector space.
        For more details, see the paper appendix.
        """
        assert (center_weight is None) or isinstance(center_weight, float)
    
        params = cppn.param_reshaper.reshape_single(params)
        layer_names = list(params['params'].keys())
        rng1, rng2 = jax.random.split(jax.random.PRNGKey(seed), 2)
        # layer_idx = jax.random.choice(rng1, len(layer_names)).item()
        # layer_name = layer_names[layer_idx]
        np.random.seed(seed)
        layer_name = np.random.choice(layer_names)
        n_rows, n_cols = params['params'][layer_name]['kernel'].shape
        i_row = jax.random.randint(rng1, (), 0, n_rows)
        e_i = jnp.eye(n_rows)[i_row]
        vec = jax.random.normal(rng2, (n_cols,))
        vec = vec/jnp.linalg.norm(vec)
        dW = e_i[:, None] @ vec[None, :]
        ts = jnp.linspace(-r, r, n)

        def gen_single_t(t):
            p = jax.tree.map(lambda x: x, params)
            p['params'][layer_name]['kernel'] = p['params'][layer_name]['kernel'] + t*dW
            p = cppn.param_reshaper.flatten_single(p)
            img = cppn.generate_image(p, img_size=img_size)
            return img

        imgs = jax.vmap(gen_single_t)(ts)
        return imgs
    return (sweep_weight_random_direction,)


@app.cell
def _(
    CPPN,
    FlattenCPPNParameters,
    np,
    partial,
    sweep_weight_random_direction,
    tqdm,
    util,
):
    rand_weight_sweep_data = {}
    for source_3 in ['picbreeder', 'sgd']:
        for genome_6 in ['skull', 'butterfly', 'apple']:
            save_dir_6 = f'data/{source_3}_{genome_6}'
            arch__5 = util.load_pkl(save_dir_6, 'arch')
            params_5 = util.load_pkl(save_dir_6, 'params')
            cppn_5 = FlattenCPPNParameters(CPPN(arch__5))
            sweep_weight_fn_2 = partial(sweep_weight_random_direction, cppn=cppn_5, img_size=64, center_weight=None, r=1, n=5)
            imgs = np.stack([sweep_weight_fn_2(params_5, seed) for seed in tqdm(range(200))])
            imgs = imgs[imgs.var(axis=1).mean(axis=(-1, -2, -3)).argsort()[::-1]]
            rand_weight_sweep_data[source_3, genome_6] = imgs  # sort by highest to lowest variance
    return (rand_weight_sweep_data,)


@app.cell
def _(plt, rand_weight_sweep_data, rearrange):
    for genome_7 in ['skull', 'butterfly', 'apple']:
        for source_4 in ['picbreeder', 'sgd']:
            plt.figure(figsize=(20, 16), dpi=50)
            for i in range(60):
                img_5 = rand_weight_sweep_data[source_4, genome_7][i]
                img_5 = rearrange(img_5, 'T H W D -> H (T W) D')
                plt.subplot(15, 4, i + 1)
                plt.imshow(img_5)
                plt.xticks([])
                plt.yticks([])
                plt.grid(False)
                for spine_2 in plt.gca().spines.values():
                    spine_2.set_edgecolor('black')
                    spine_2.set_linewidth(1)
            plt.suptitle(f'{source_4.capitalize()} {genome_7.capitalize()} Weight Sweeps', fontsize=20, y=0.99)
            plt.tight_layout()
            plt.show()
    return


@app.cell
def _():
    import marimo as mo
    return (mo,)


if __name__ == "__main__":
    app.run()
