"""Regenerate the tiny synthetic talker-decode fixture. Development only: requires onnx.

No pretrained weights. The graph has the Qwen3-TTS talker decode interface with
2 layers, 1 KV head, head_dim 2, hidden size 4 and 3 logits:
- present_keys = past_keys + the new position (inputs_embeds reshaped).
- present_values = past_values + twice the new position.
- hidden_states = inputs_embeds + sum(past_keys).
- logits = hidden_states[..., :3] + sum(past_values).
So every output depends on the whole cache that was passed in.
"""

from pathlib import Path

import onnx


MODEL = """
<ir_version: 9, opset_import: ["" : 13]>
"qwen-talker-decode" (
    float[1,1,4] inputs_embeds, int64[1,N] attention_mask, int64[3,1,1] position_ids,
    float[2,1,1,P,2] past_keys, float[2,1,1,P,2] past_values
) => (
    float[1,1,3] logits, float[1,1,4] hidden_states,
    float[2,1,1,Q,2] present_keys, float[2,1,1,Q,2] present_values
) <int64[5] kv_shape = {2,1,1,1,2}, float[1] two = {2.0},
   int64[1] starts = {0}, int64[1] ends = {3}, int64[1] axes = {2}>
{
    new_kv = Reshape(inputs_embeds, kv_shape)
    present_keys = Concat<axis = 3>(past_keys, new_kv)
    doubled = Mul(new_kv, two)
    present_values = Concat<axis = 3>(past_values, doubled)
    key_sum = ReduceSum<keepdims = 0>(past_keys)
    value_sum = ReduceSum<keepdims = 0>(past_values)
    hidden_states = Add(inputs_embeds, key_sum)
    sliced = Slice(hidden_states, starts, ends, axes)
    logits = Add(sliced, value_sum)
}
"""


if __name__ == "__main__":
    model = onnx.parser.parse_model(MODEL)
    onnx.checker.check_model(model, full_check=True)
    onnx.save_model(model, Path(__file__).parent / "talker-decode.onnx")
