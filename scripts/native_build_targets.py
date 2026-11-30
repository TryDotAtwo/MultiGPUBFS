"""Explicit code targets shared by native build and CPU regression."""
from multigpubfs.architecture_support import NATIVE_ARCHITECTURES,PTX_ARCHITECTURES


def targets(variant=None,target=None):
    if target is not None:
        requested = target.split(',')
        supported = {str(arch) for arch in NATIVE_ARCHITECTURES}
        if variant is None:
            # Opt-in source builds for Pascal and Volta. The pinned assets
            # and selective diagnostic release use the published inventory.
            supported.update(('61', '70'))
        elif variant != 'shared-sm120' or len(requested) != 1:
            raise ValueError('UNPUBLISHED_NATIVE_TARGET')
        if len(set(requested)) != len(requested) or not set(requested) <= supported:
            raise ValueError('UNPUBLISHED_NATIVE_TARGET')
        arches = sorted(map(int, requested))
        return arches, [], ';'.join(f'{arch}-real' for arch in arches)
    if variant == 'shared-legacy':
        return [75, 86], [], '75;86'
    arches = list(NATIVE_ARCHITECTURES)
    ptx = list(PTX_ARCHITECTURES)
    return arches, ptx, ';'.join([f'{arch}-real' for arch in arches] + [f'{arch}-virtual' for arch in ptx])
