"""在训练首批到达后预启动首轮持久验证加载器。

模块: src/training/validation_prefetch.py
依赖: 标准库
读取配置: —
对外接口: prefetch_first_validation
"""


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
        # 此处再次调用 iter(loader) 会重置持久迭代器并丢弃已预取批次。
        batches, self._pending = self._pending, None
        return batches


def prefetch_first_validation(train_loader, validation_loader):
    """在取得首个训练批后启动验证迭代器，并在首轮验证中仅消费一次。"""
    if not validation_loader.num_workers or not validation_loader.persistent_workers:
        return train_loader, validation_loader
    first = _FirstValidation(validation_loader)
    return (_LoaderView(train_loader, first.training_batches),
            _LoaderView(validation_loader, first.validation_batches))
