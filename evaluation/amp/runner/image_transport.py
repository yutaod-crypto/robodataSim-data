"""Exact, session-local image reuse. Never share images across episode/session resets."""
import base64
import hashlib


class ImageEncoder:
    def __init__(self, inputs, known, request_id, tool_names=None):
        self.inputs = inputs
        self.known = known
        self.request_id = request_id
        self.tool_names = tool_names or {}
        self.images = []
        self.hashes = []
        self.references = []

    def encode(self, obj, force=False):
        if isinstance(obj, list):
            return [self.encode(x, force) for x in obj]
        if not isinstance(obj, dict):
            return obj
        if obj.get('type') == 'tool_result':
            # Explicit requests for a saved image must actually reattach it.
            force = force or self.tool_names.get(obj.get('tool_use_id')) == 'view_image'
        if obj.get('type') == 'image':
            source = obj['source']
            media = source.get('media_type')
            if media not in ('image/png', 'image/jpeg'):
                raise ValueError('Only inline PNG/JPEG images supported')
            raw = base64.b64decode(source['data'], validate=True)
            sha = hashlib.sha256(raw).hexdigest()
            if not force and sha in self.known:
                ref = {'type': 'same_image_reference', 'sha256': sha,
                       'previous_attachment': self.known[sha],
                       'note': 'Byte-identical to that image in this session; not a new view. Use view_image to reattach if needed.'}
                self.references.append(ref)
                return ref
            name = f'image_{len(self.images):03d}_{sha[:12]}' + ('.png' if media == 'image/png' else '.jpg')
            (self.inputs / name).write_bytes(raw)
            self.images.append(name)
            self.hashes.append(sha)
            ref = {'request_id': self.request_id, 'number': len(self.images), 'name': name}
            self.known[sha] = ref
            return {'type': 'attached_image', **ref, 'sha256': sha}
        return {k: self.encode(v, force) for k, v in obj.items()}


def tool_names(messages):
    return {b['id']: b['name'] for m in messages
            if isinstance(m.get('content'), list) for b in m['content']
            if b.get('type') == 'tool_use'}
