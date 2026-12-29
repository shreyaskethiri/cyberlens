"""Synthetic interlace examples; field-order provenance still requires metadata."""

import numpy as np
import pytest
from m4_standalone.interlace import separate_fields,comb_score


def test_synthetic_p7_exact_field_rows_and_declared_order():
    source=np.arange(12*18,dtype=np.uint8).reshape(12,18)
    for order in ("top_first","bottom_first"):
        pair=separate_fields(source,declared_order=order)
        top,bottom=(pair.first,pair.second) if order=="top_first" else (pair.second,pair.first)
        assert np.array_equal(top,source[0::2]) and np.array_equal(bottom,source[1::2])
        assert pair.order_status=="DECLARED_NOT_INDEPENDENTLY_VERIFIED"
        assert not np.shares_memory(pair.first,source)


def test_synthetic_p7_comb_auc_exceeds_099():
    positive=[]; negative=[]
    for seed in range(1001,1201):
        rng=np.random.default_rng(seed)
        x=np.linspace(0,5*np.pi,96)
        base=(110+70*np.sin(x+seed*.001)+rng.normal(0,1,96)).clip(0,255).astype(np.uint8)
        progressive=np.tile(base,(64,1))
        shifted=np.roll(progressive,9,axis=1)
        interlaced=progressive.copy(); interlaced[1::2]=shifted[1::2]
        negative.append(comb_score(progressive));positive.append(comb_score(interlaced))
    auc=sum(p>n for p in positive for n in negative)/(len(positive)*len(negative))
    assert auc>.99


def test_synthetic_p7_rejects_unknown_order_and_invalid_mask():
    a=np.zeros((12,16),np.uint8)
    with pytest.raises(ValueError,match="declared"):
        separate_fields(a)
    with pytest.raises(ValueError,match="mask"):
        comb_score(a,motion_mask=np.ones((10,16),bool))


def test_synthetic_p7_wrong_declared_chronology_never_becomes_verified():
    earlier=np.tile(np.arange(16,dtype=np.uint8),(6,1))
    later=np.roll(earlier,3,axis=1)
    frame=np.empty((12,16),np.uint8);frame[0::2]=earlier;frame[1::2]=later
    correct=separate_fields(frame,declared_order="top_first")
    wrong=separate_fields(frame,declared_order="bottom_first")
    assert np.array_equal(correct.first,earlier) and np.array_equal(wrong.first,later)
    assert correct.order_status==wrong.order_status=="DECLARED_NOT_INDEPENDENTLY_VERIFIED"
