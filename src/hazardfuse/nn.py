"""The HazardFuse network (Keras) and the patch pipeline (notebook section 5, `build_hazardfuse` and
`HazardFuseModel`)."""
import numpy as np
import tensorflow as tf
from tensorflow.keras import Model, layers


def build_hazardfuse(input_shape, dropout=0.30, band_attention=True, center_branch=True, spatial_branch=True,
                     fusion_gate=True, name="HazardFuse"):
    """HazardFuse: center-pixel band-attention branch, patch spatial-embedding branch and gated fusion.

    input_shape: (patch, patch, bands). The switches remove one component each (ablation). Output: probability that
    the center pixel belongs to class 1 (higher HI). With 63 input bands and the default settings the network has
    97,121 parameters (96,929 trainable)."""
    if not (center_branch or spatial_branch):
        raise ValueError("at least one branch is needed")
    h, w, bands = input_shape
    inp = layers.Input(input_shape, name="patch")
    branches = []
    if center_branch:                                       # center-pixel band-attention branch
        center = layers.Reshape((bands,), name="center_pixel")(
            layers.Cropping2D(((h // 2, h // 2), (w // 2, w // 2)), name="center_crop")(inp))
        if band_attention:
            a = layers.Dense(max(16, bands // 2), activation="relu", name="band_attention_hidden")(center)
            a = layers.Dense(bands, activation="sigmoid", name="band_attention")(a)
            px = layers.Concatenate(name="raw_and_attended")([center, layers.Multiply(name="attended_bands")([center, a])])
        else:
            px = center
        px = layers.Dense(96, activation="relu", name="center_embedding")(px)
        branches.append(layers.Dropout(dropout, name="center_dropout")(px))
    if spatial_branch:                                      # patch spatial-embedding branch
        s = inp
        for k, f in enumerate((32, 64), start=1):
            s = layers.Conv2D(f, 3, padding="same", use_bias=False, name=f"spatial_conv{k}")(s)
            s = layers.Activation("relu", name=f"spatial_relu{k}")(layers.BatchNormalization(name=f"spatial_bn{k}")(s))
        s = layers.MaxPooling2D(name="spatial_pool")(s)
        s = layers.SeparableConv2D(96, 3, padding="same", activation="relu", name="spatial_sepconv")(s)
        s = layers.GlobalAveragePooling2D(name="spatial_embedding")(s)
        branches.append(layers.Dropout(dropout, name="spatial_dropout")(s))
    fused = layers.Concatenate(name="fusion")(branches) if len(branches) == 2 else branches[0]
    joint = layers.Dense(96, activation="relu", name="joint_embedding")(fused)
    if fusion_gate and len(branches) == 2:
        joint = layers.Multiply(name="gated_fusion")([joint, layers.Dense(96, activation="sigmoid", name="fusion_gate")(fused)])
    joint = layers.Dropout(dropout, name="joint_dropout")(joint)
    out = layers.Dense(1, activation="sigmoid", dtype="float32", name="p_higher_hi")(joint)
    return Model(inp, out, name=name)


def network_from_cfg(cfg, n_bands):
    p = cfg["patch"]
    return build_hazardfuse((p, p, n_bands), cfg["dropout"], cfg["band_attention"], cfg["center_branch"],
                            cfg["spatial_branch"], cfg["fusion_gate"])


class Patches:
    """Reflect-padded standardised stack of one site; patches are cut on the fly around (row, col) pixels."""

    def __init__(self, X, patch):
        self.p, self.nb = int(patch), int(X.shape[-1])
        pad = self.p // 2
        self.xpad = tf.constant(np.pad(X.astype(np.float32), ((pad, pad), (pad, pad), (0, 0)), mode="reflect"))

    def fetch(self, r, c):
        return tf.slice(self.xpad, [r, c, 0], [self.p, self.p, self.nb])

    def predict_dataset(self, mask, batch):
        r, c = np.nonzero(mask)
        return (tf.data.Dataset.from_tensor_slices((r.astype(np.int32), c.astype(np.int32)))
                .map(self.fetch, num_parallel_calls=tf.data.AUTOTUNE).batch(batch).prefetch(tf.data.AUTOTUNE))

    def train_dataset(self, mask, Y, weights, batch, training, seed):
        """Labelled patches of `mask` with class weights (w_neg, w_pos); training: shuffled, random quarter turn and
        flips."""
        r, c = np.nonzero(mask)
        lab = Y[r, c].astype(np.float32)
        wt = np.where(lab == 1, weights[1], weights[0]).astype(np.float32)

        def aug(x):
            x = tf.image.rot90(x, k=tf.random.uniform([], 0, 4, dtype=tf.int32))
            return tf.image.random_flip_up_down(tf.image.random_flip_left_right(x))

        ds = tf.data.Dataset.from_tensor_slices((r.astype(np.int32), c.astype(np.int32), lab, wt))
        if training:
            ds = ds.shuffle(len(lab), seed=seed, reshuffle_each_iteration=True)
        ds = ds.map(lambda r_, c_, y_, w_: ((aug(self.fetch(r_, c_)) if training else self.fetch(r_, c_)), y_, w_),
                    num_parallel_calls=tf.data.AUTOTUNE)
        return ds.batch(batch).prefetch(tf.data.AUTOTUNE)
