"""Start the first persistent validation iterator during training."""


class _LoaderView:
    def __init__(self, loader, iterate):
        self._loader = loader
        self._iterate = iterate

    def __iter__(self):
        return self._iterate(self._loader)

    def __len__(self):
        return len(self._loader)

    def __getattr__(self, name):
        return getattr(self._loader, name)


class _FirstValidation:
    def __init__(self, validation_loader):
        self._validation_loader = validation_loader
        self._pending = None

    def training_batches(self, loader):
        batches = iter(loader)
        if self._validation_loader is not None:
            for batch in batches:
                self._pending = iter(self._validation_loader)
                self._validation_loader = None
                yield batch
                break
        yield from batches

    def validation_batches(self, loader):
        self._validation_loader = None
        if self._pending is None:
            return iter(loader)
        # Calling iter(loader) here would reset its persistent iterator and discard prefetch.
        batches, self._pending = self._pending, None
        return batches


def prefetch_first_validation(train_loader, validation_loader):
    """Start validation after fetching the first training batch, then consume it once."""
    if not validation_loader.num_workers or not validation_loader.persistent_workers:
        return train_loader, validation_loader
    first = _FirstValidation(validation_loader)
    return (_LoaderView(train_loader, first.training_batches),
            _LoaderView(validation_loader, first.validation_batches))
