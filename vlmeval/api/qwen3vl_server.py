from .gpt import GPT4V


class Qwen3VLServerAPI(GPT4V):
    """GPT4V variant for hitting a local vLLM Qwen3-VL server, aligned with
    the offline Qwen3VLChat(use_vllm=True) path:
      - offline sends raw pixel tensors to vLLM (no compression); the
        default JPEG re-encoding in OpenAIWrapper.prepare_itlist introduces
        a lossy step this path doesn't have, so we switch to lossless PNG.
    """

    def prepare_itlist(self, inputs):
        import math

        import numpy as np
        from PIL import Image

        from vlmeval.smp import encode_image_to_base64

        assert np.all([isinstance(x, dict) for x in inputs])
        has_images = np.sum([x['type'] == 'image' for x in inputs])
        if not has_images:
            assert all([x['type'] == 'text' for x in inputs])
            text = '\n'.join([x['value'] for x in inputs])
            return [dict(type='text', text=text)]

        content_list = []
        for msg in inputs:
            if msg['type'] == 'text' and msg['value']:
                content_list.append(dict(type='text', text=msg['value']))
            elif msg['type'] == 'image':
                img = Image.open(msg['value'])
                target_size = self.img_size if self.img_size > 0 else -1
                b64 = encode_image_to_base64(
                    img, target_size=target_size, fmt='PNG',
                    max_file_size=self.max_file_size)
                img_struct = dict(url=f'data:image/png;base64,{b64}',
                                  detail=self.img_detail)
                content_list.append(dict(type='image_url', image_url=img_struct))
        return content_list
