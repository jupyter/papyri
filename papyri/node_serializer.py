"""
Internally-tagged Node -> dict serializer.

Unlike ``serde`` (which tags unions externally, i.e. wraps each value
in ``{"type": ..., "data": ...}``), this serializer folds the tag into the
value itself: every serialized Node dict carries a ``"type"`` key alongside
its regular fields. The tag is either the class's ``type`` class-attribute
(if set, e.g. ``"inlineCode"``) or the class name.

Used by ``Node.to_dict`` / ``Node.to_json``.
"""

from typing import Any

from .serde import _is_union, _union_args
from .serde import get_type_hints as gth

base_types = {int, str, bool, type(None)}


def serialize(instance: Any, annotation: Any) -> Any:
    # In-memory intermediates (``UnserializableNode``, e.g. an
    # ``UnprocessedDirective``) have no representation at all. ``cbor``/
    # ``to_json`` reject the top-level case; this guard rejects them when
    # nested inside another node's fields.
    if getattr(instance, "_dont_serialise", False):
        raise NotImplementedError(instance._why_unserializable())
    try:
        if annotation in base_types:
            # print("BASE", instance)
            assert isinstance(instance, annotation), f"{instance} {annotation}"
            return instance

        origin = getattr(annotation, "__origin__", None)
        if origin in (list, tuple):
            assert isinstance(instance, (list, tuple)), f"{instance} {origin}"
            inner_annotation = annotation.__args__
            # tuple[T, ...] has __args__ == (T, Ellipsis); use index 0 in both cases.
            return [serialize(x, inner_annotation[0]) for x in instance]
        if origin is dict:
            assert isinstance(instance, origin)
            _key_annotation, value_annotation = annotation.__args__
            # assert key_annotation == str, key_annotation
            return {k: serialize(v, value_annotation) for k, v in instance.items()}
        if _is_union(annotation):
            inner_annotation = _union_args(annotation)
            if len(inner_annotation) == 2 and inner_annotation[1] == type(None):
                # assert inner_annotation[0] is not None
                # here we are optional; we _likely_ can avoid doing the union trick and store just the type, or null
                if instance is None:
                    return None
                else:
                    return serialize(instance, inner_annotation[0])
            assert type(instance) in inner_annotation, (
                f"{type(instance)} not in {inner_annotation}, {instance} or type {type(instance)}"
            )
            ma = [x for x in inner_annotation if type(instance) is x]
            # assert len(ma) == 1
            ann_ = ma[0]
            serialized_data = serialize(instance, ann_)
            type_ = ann_.__name__
            if hasattr(ann_, "type"):
                type_ = ann_.type
            if isinstance(serialized_data, dict):
                return {**serialized_data, "type": type_}
            return {"data": serialized_data, "type": type_}
        if (
            (type(annotation) is type)
            and annotation.__module__ not in ("builtins", "typing")
            and (instance.__class__.__name__ == getattr(annotation, "__name__", None))
        ) or type(instance) == annotation:
            data = {}
            type_ = type(instance).__name__
            if hasattr(instance, "type"):
                type_ = instance.type
            data["type"] = type_
            for k, ann in gth(type(instance)).items():  # type: ignore[arg-type]
                data[k] = serialize(getattr(instance, k), ann)
            return data
        # Every branch above returns. Falling through means the value does not
        # match its declared annotation -- e.g. a node subclass in a field
        # typed as the base class. Without this the function returned None
        # implicitly and the field was written to the bundle as JSON ``null``,
        # losing the content with no diagnostic.
        raise AssertionError(
            f"cannot serialize {instance!r} of type {type(instance)} "
            f"as annotation {annotation!r}"
        )
    except Exception as e:
        e.add_note(f"serializing {instance.__class__}")
        raise
