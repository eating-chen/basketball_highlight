import unittest
from importlib.util import find_spec

if find_spec('torchvision') is None:
    raise unittest.SkipTest('requires detection extra')
import torch
from training.train_augmented import augment


class ClipAugmentation(unittest.TestCase):
    def test_same_transform_for_all_frames(self):
        clip=torch.rand(4,3,1,7,9).repeat(1,1,16,1,1)
        a=augment(clip,torch.Generator().manual_seed(43))
        torch.testing.assert_close(a,a[:,:,:1].expand_as(a))
        self.assertFalse(torch.equal(a,clip))
        self.assertTrue(a.is_contiguous(memory_format=torch.channels_last_3d))

    def test_resume_and_motion(self):
        x=torch.arange(16).float().view(1,1,16,1,1).expand(4,3,16,8,8)
        gen=torch.Generator().manual_seed(20)
        saved=gen.get_state()
        a=augment(x,gen)
        self.assertTrue((a[:,:,1:]>a[:,:,:-1]).all())
        torch.testing.assert_close(a,augment(x,gen.set_state(saved)))

    def test_paired_coverage_and_matching_random_stream(self):
        from training.train_augmented import paired_mask
        fixed=torch.Generator().manual_seed(43)
        random=torch.Generator().manual_seed(43)
        for first in (3,5,7,9):
            seen=torch.zeros(317,2,dtype=torch.int)
            for epoch in (first,first+1):
                order=torch.randperm(317,generator=fixed)
                self.assertTrue(torch.equal(order,torch.randperm(317,generator=random)))
                for ids in order.split(4):
                    mask=paired_mask(ids,epoch)
                    seen[ids,mask.long()]+=1
                    x=torch.arange(5.).view(1,1,1,1,5).expand(len(ids),1,16,1,5)
                    a=augment(x,fixed,mask)
                    b=augment(x,random)
                    self.assertTrue(torch.equal(a[:,0,0,0,0]>a[:,0,0,0,-1],mask))
                    torch.testing.assert_close(a.sort(-1).values,b.sort(-1).values)
            self.assertTrue(torch.all(seen==1))
