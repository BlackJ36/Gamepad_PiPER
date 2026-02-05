from experiments.piper_task.config import TrainConfig as PiperTaskTrainConfig

CONFIG_MAPPING = {
    "piper_task": PiperTaskTrainConfig,
}

# Franka experiments (require franka_env — skip if not installed)
try:
    from experiments.ram_insertion.config import TrainConfig as RAMInsertionTrainConfig
    from experiments.usb_pickup_insertion.config import TrainConfig as USBPickupInsertionTrainConfig
    from experiments.object_handover.config import TrainConfig as ObjectHandoverTrainConfig
    from experiments.egg_flip.config import TrainConfig as EggFlipTrainConfig
    CONFIG_MAPPING.update({
        "ram_insertion": RAMInsertionTrainConfig,
        "usb_pickup_insertion": USBPickupInsertionTrainConfig,
        "object_handover": ObjectHandoverTrainConfig,
        "egg_flip": EggFlipTrainConfig,
    })
except ImportError:
    pass
