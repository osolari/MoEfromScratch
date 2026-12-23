"""Check category denominators, the checkpoint split and all decoder controls."""
import csv
import math

import pytest
import torch
from torch.testing import assert_close

from step_01_shared import ROOT, documents, load_dense, windows
from step_05_usage import categories, usage
from step_06_split_decoder import convert, save, study, validation


def test_chapter_two_character_ids():
    text = " .\nabcdefghijklmnopqrstuvwxyz"
    labels = [0 if ch==" " else 1 if ch in "aeiou" else 2 for ch in text]
    assert categories(torch.arange(len(text)).reshape(1,-1)).tolist() == labels


@pytest.mark.parametrize("aligned", [True,False])
def test_balanced_load_does_not_determine_tv(aligned):
    a,b = [0,1],[2,3]
    ids = torch.tensor([a,a,b,b] if aligned else [a,b,a,b])
    counts,p,tv = usage(ids,torch.tensor([0,0,1,1]),4)
    assert counts.sum(dim=0).tolist() == [2]*4
    assert p.sum(dim=1).tolist() == [1.,1.,0.]
    assert p[0].tolist() == ([.5,.5,0.,0.] if aligned else [.25]*4)
    assert tv.item() == (.5 if aligned else 0.)


def test_category_size_weights_and_unused_experts():
    ids = torch.tensor([[0,1],[0,1],[0,1],[2,3]])
    counts,p,tv = usage(ids,torch.tensor([0,0,0,2]),5)
    assert counts.sum(1).tolist() == [6,0,2]
    assert p[2].tolist() == [0.,0.,.5,.5,0.]
    assert_close(p[1],torch.zeros(5,dtype=torch.double))
    assert tv.item() == .75*.25+.25*.75


def test_counts_precede_admission_and_ignore_slot_order():
    x = torch.tensor([[1,2],[2,0],[1,3],[3,1]])
    y = torch.tensor([2,1,0,2])
    a = usage(x,y,4)
    b = usage(x.flip(1),y,4)
    c = usage(x.flip(0),y.flip(0),4)
    for first,second,third in zip(a,b,c):
        assert_close(first,second)
        assert_close(first,third)
    assert a[0].sum() == x.numel()


@pytest.mark.parametrize("bad", [[-1,1],[1,3],[1.,2.],[1],[[0],[1]]])
def test_invalid_categories(bad):
    with pytest.raises(ValueError):
        usage(torch.tensor([[0,1],[1,2]]),torch.tensor(bad),4)


@pytest.mark.parametrize("bad", [[[1,1]], [[-1,0]], [[0,4]], [[1.,2.]]])
def test_invalid_pairs(bad):
    with pytest.raises(ValueError):
        usage(torch.tensor(bad),torch.tensor([1]),4)


def test_panel_is_reproducible_and_uses_validation_targets():
    _,docs = documents(seed=17)
    expected = windows(docs,16)[torch.arange(0,88,11)]
    assert validation().shape == (8,17)
    assert torch.equal(validation(),expected)


def test_wrong_panel_size_fails_before_inference():
    with pytest.raises(ValueError):
        study(load_dense(),validation()[:7])


@pytest.mark.parametrize("swap", [False, True])
def test_copy_exact_slices_without_aliasing(swap):
    dense = load_dense()
    model = convert(dense,swap)
    old = dense.blocks[-1].ffn
    layer = model.blocks[-1].ffn
    assert not model.training
    assert not any(p.requires_grad for p in model.parameters())
    assert sum(p.numel() for p in model.parameters()) == 23168-6144+9216+128
    assert sum(p.numel() for p in dense.parameters()) == 23168
    eye = torch.eye(32,dtype=torch.float64)
    assert_close(layer.router.weight,torch.stack([eye[0],-eye[0],eye[1],-eye[1]]))
    assert layer.bias.count_nonzero() == 0
    assert layer.c == 16
    for name,param in dense.named_parameters():
        if not name.startswith("blocks.1.ffn."):
            new = model.get_parameter(name)
            assert new.data_ptr() != param.data_ptr()
            assert_close(new,param,atol=0,rtol=0)
    shared = layer.shared.experts[0]
    assert_close(shared.up.weight,old.up.weight[:32])
    assert_close(shared.gate.weight,old.gate.weight[:32])
    assert_close(shared.down.weight,old.down.weight[:,:32])
    for i,expert in enumerate(layer.bank):
        start = 32 if ((i<2) != swap) else 48
        cut = slice(start,start+16)
        assert_close(expert.up.weight,old.up.weight[cut])
        assert_close(expert.gate.weight,old.gate.weight[cut])
        assert_close(expert.down.weight,2*old.down.weight[:,cut])
    for key in ("up","down","gate"):
        pointers = [getattr(m,key).weight.data_ptr() for m in layer.bank]
        assert len(set(pointers))==4


@torch.no_grad()
def test_swapping_preserves_routes_and_reflects_vector_error():
    dense = load_dense()
    x = validation()[:,:-1]
    a = dense.blocks[0](dense.embed(x))
    block = dense.blocks[1]
    u = a + block.attn(block.norm1(a))
    z = block.norm2(u)
    normal = convert(dense).blocks[1].ffn.parts(z)
    swapped = convert(dense,True).blocks[1].ffn.parts(z)
    assert normal.keep.all() and swapped.keep.all()
    assert torch.equal(normal.ids,swapped.ids)
    assert_close(normal.gates,swapped.gates,rtol=0,atol=0)
    assert_close(normal.shared,swapped.shared)
    assert not torch.allclose(normal.routed,swapped.routed)
    a = normal.shared + normal.routed
    b = swapped.shared + swapped.routed
    assert_close((a+b)/2,block.ffn(z),atol=1e-12,rtol=0)


@torch.no_grad()
def test_panel_equals_single_windows():
    model = convert(load_dense())
    x = validation()[:,:-1]
    independent = torch.cat([model(row[None]) for row in x])
    assert_close(model(x),independent,rtol=0,atol=1e-10)


def test_all_columns_match_the_independent_reference(tmp_path):
    rows = validation()
    data = study(load_dense(),rows)
    labels,ids,w,values = data
    assert torch.equal(labels,categories(rows[:,:-1]))
    assert len(labels) == 128
    assert ids.shape == w.shape == (128,2)
    assert (w[:,0]>.5).all()
    assert_close(w.sum(1),w.new_ones(128),atol=1e-14,rtol=0)
    assert ((ids[:,0]//2)!=(ids[:,1]//2)).all()
    count,share,tv = usage(ids,labels,4)
    assert count.tolist() == [[1,26,2,25],[17,22,34,5],[23,39,41,21]]
    assert_close(share.sum(1),share.new_ones(3))
    assert tv.item() == pytest.approx(.1710205078125,abs=1e-12)
    assert_close(values["equal"],values["baseline"],rtol=0,atol=1e-10)
    path = tmp_path/"decoder.csv"
    save(path,*data)
    with pytest.raises(FileExistsError):
        save(path,*data)
    reference = ROOT/"reference/ch08/decoder.csv"
    with reference.open(newline="") as a, path.open(newline="") as b:
        expected, actual = csv.DictReader(a),csv.DictReader(b)
        assert actual.fieldnames == expected.fieldnames
        for n,(row,ref) in enumerate(zip(actual,expected,strict=True)):
            assert (int(row["window"]),int(row["position"])) == divmod(n,16)
            for key in expected.fieldnames[:5]:
                assert row[key] == ref[key],(n,key)
            for key in expected.fieldnames[5:]:
                assert math.isfinite(float(row[key]))
                assert float(row[key]) == pytest.approx(float(ref[key]),abs=1e-9,rel=0),(n,key)
        assert n+1 == 128
