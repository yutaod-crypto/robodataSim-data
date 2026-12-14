"""Use upstream elision rules but leave headroom to avoid trim on every turn.

This is a declared context-policy adaptation for native session transport.
AMP still owns the retained history, including saved-image pointers and newest
message protection. No summaries, task hints or hidden cross-episode memory.
"""
from amp.agents.context import ContextWindow, image_pointer

class HeadroomContext(ContextWindow):
    # Keep the upstream trigger (80 images / 18 MB base64), but leave enough
    # headroom to amortize an account-session rebuild. All saved image paths
    # remain in AMP history; there are no generated summaries or task hints.
    image_keep_target = 12

    def trim_images(self):
        if (len(self.images) <= self.max_images and
                sum(n for *_, n in self.images) <= self.max_image_b64):
            return 0
        target = min(self.image_keep_target, self.max_images * 3 // 4)
        dropped = 0
        while self.images and (len(self.images) > target or
                sum(n for *_, n in self.images) > self.max_image_b64 / 4):
            container, block, label, _ = self.images.pop(0)
            for i, current in enumerate(container):
                if current is block:
                    container[i] = image_pointer(label)
            self._image_tokens.pop(id(block), None)
            dropped += 1
        return dropped

    def fit(self, system, tools, messages):
        if not self.context_tokens:
            return None
        threshold=self.budget_fraction
        if self.estimate(system,tools,messages)*self.token_ratio <= threshold*self.context_tokens:
            return None
        try:
            self.budget_fraction=threshold*.75
            result=super().fit(system,tools,messages)
            if result:
                result['trigger_budget_tokens']=int(threshold*self.context_tokens)
                result['policy']='upstream_elision_25_percent_headroom'
            return result
        finally:
            self.budget_fraction=threshold
