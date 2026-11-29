from keras import Model, layers

# from keras.layers.advanced_activations import PReLU, LeakyReLU

import warnings

warnings.filterwarnings("ignore")


def off_the_shelf(input, options):
    # base_filters = 48
    base_filters = options["base_filters"]

    c1 = layers.Conv3D(
        base_filters,
        (3, 3, 3),
        padding="same",
        data_format="channels_first",
        activation=options["activation"],
    )(input)
    # c1 = Conv3D(base_filters, (3, 3, 3), border_mode='same')(input)
    # p1 = LeakyReLU()(c1)
    b1 = layers.BatchNormalization(axis=1)(c1)
    if options["dropout_mc"]:
        b1 = layers.Dropout(options["dropout_1"])(b1)
    m1 = layers.MaxPooling3D(
        (2, 2, 2), strides=(2, 2, 2), data_format="channels_first"
    )(b1)

    c2 = layers.Conv3D(
        base_filters * 2,
        (3, 3, 3),
        padding="same",
        data_format="channels_first",
        activation=options["activation"],
    )(m1)
    # c2 = Conv3D(base_filters*2, (3, 3, 3), border_mode='same')(m1)
    # p2 = LeakyReLU()(c2)
    b2 = layers.BatchNormalization(axis=1)(c2)
    if options["dropout_mc"]:
        b2 = layers.Dropout(options["dropout_2"])(b2)
    m2 = layers.MaxPooling3D(
        (2, 2, 2), strides=(2, 2, 2), data_format="channels_first"
    )(b2)

    return m2


def create_off_the_shelf(options):
    """
    Creates a custom off-the-shelf CNN
    :param nb_classes: number of classes
    :return: Keras Model with 1 input (patch_size) and 1 output
    """
    nb_classes = options["nb_classes"]
    channels = options["channels"]
    shape = options["patch_size"]

    init = layers.Input((channels, shape[0], shape[1], shape[2]))

    x = off_the_shelf(init, options)

    # Dropout
    x = layers.Dropout(options["dropout_3"])(x)

    x = layers.Conv3D(
        nb_classes, (3, 3, 3), padding="same", data_format="channels_first"
    )(x)
    x = layers.MaxPooling3D((4, 4, 4), data_format="channels_first")(x)

    x = layers.Flatten()(x)

    # Output
    out = layers.Activation("softmax")(x)

    model = Model(inputs=init, outputs=[out], name="off_the_shelf")

    return model
