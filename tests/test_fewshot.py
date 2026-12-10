from tala.evaluation.fewshot import lambada_validation_demos


def test_lambada_demonstrations_exclude_overlap_and_preserve_order():
    validation = [
        {"text": "A TEST sentence!"},
        {"text": "Café first"},
        {"text": "CAFE, first."},
        {"text": "Another validation item"},
    ]
    test = [{"text": "A test sentence."}]

    assert lambada_validation_demos(validation, test) == [validation[1], validation[3]]
