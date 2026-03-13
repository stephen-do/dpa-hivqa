from torch.utils.data._utils.collate import default_collate


def custom_collate(batch):
    """Module-level collate function that preserves dict fields as lists.

    This must be defined at module scope so it can be pickled / imported by
    multiprocessing workers when using the 'spawn' start method.
    """
    if len(batch) == 0:
        return batch
    elem = batch[0]
    if isinstance(elem, (list, tuple)):
        transposed = list(zip(*batch))
        collated = []
        for field in transposed:
            first = field[0]
            if isinstance(first, dict):
                collated.append(list(field))
            else:
                collated.append(default_collate(list(field)))
        return tuple(collated)
    else:
        return default_collate(batch)
