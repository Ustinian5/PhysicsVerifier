import pytest

from scripts.paired_rag_study import final_text


def message(text, **metadata):
    return dict(type='message', role='assistant', content=[dict(type='output_text', text=text)], **metadata)


def test_recover_single_expert_final_from_stream_envelope():
    final = '{"semantic_audit":{"status":"no_error_found"}}'
    result = dict(output=[message(' '), dict(type='reasoning'), message(final, phase='final_answer')])
    assert final_text(result) == final
    assert result['output'][0]['content'][0]['text'] == ' '


@pytest.mark.parametrize('items', [
    [message('first'), message('second', phase='final_answer')],
    [message('comment', phase='commentary')],
    [message(' ')],
    [dict(type='function_call'), message('answer')],
])
def test_substantive_extra_messages_and_tool_calls_cannot_enter_a_case(items):
    with pytest.raises(ValueError):
        final_text(dict(output=items))
