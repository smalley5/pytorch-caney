from .abi_3dcloud_datamodule import AbiToa3DCloudDataModule
from .abi_3dcloud_track_datamodule import AbiToa3DCloudTrackDataModule
from .abi_reflectivity_track_datamodule import AbiToaReflectivityTrackDataModule
from .modis_toa_mim_datamodule import ModisToaMimDataModule


DATAMODULES = {
    'abitoa3dcloud': AbiToa3DCloudDataModule,
    'abitoa3dcloud_track': AbiToa3DCloudTrackDataModule,
    'abitoa_reflectivity_track': AbiToaReflectivityTrackDataModule,
    'modistoamimpretrain': ModisToaMimDataModule,
}


def get_available_datamodules():
    return {name: cls for name, cls in DATAMODULES.items()}
