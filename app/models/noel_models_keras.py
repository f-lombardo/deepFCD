from keras import losses
from keras.optimizers import Adadelta

from models.model_builder import *


def compile_model(model):
    model.compile(
        optimizer=Adadelta(learning_rate=1.0),
        loss=losses.binary_crossentropy,
        metrics=["accuracy"],
    )


def off_the_shelf_model(options):
    """
    Inputs:
    - model_options:

    Output:
    - nets = list of models (CNN1, CNN2)
    """

    # model options

    # --------------------------------------------------
    # first model
    # --------------------------------------------------
    model_1 = create_off_the_shelf(options)
    if options["parallel_gpu"]:
        raise ValueError(
            "parallel_gpu is not supported after migrating to Keras 3; "
            "use a Keras distribution strategy instead."
        )
    compile_model(model_1)

    # --------------------------------------------------
    # second model
    # --------------------------------------------------
    model_2 = create_off_the_shelf(options)
    if options["parallel_gpu"]:
        raise ValueError(
            "parallel_gpu is not supported after migrating to Keras 3; "
            "use a Keras distribution strategy instead."
        )
    compile_model(model_2)

    return [model_1, model_2]
