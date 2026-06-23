import torch


def compute_alpha(beta, t):
    beta = torch.cat([torch.zeros(1).to(beta.device), beta], dim=0)
    a = (1 - beta).cumprod(dim=0).index_select(0, t + 1).view(-1, 1, 1, 1)
    return a


def generalized_steps(x, x_cond, seq, model, b, eta=0.):
    with torch.no_grad():
        n = x.size(0)
        seq_next = [-1] + list(seq[:-1])
        x0_preds = []
        xs = [x]

        # 1. Format the conditional canvas as the Cross-Attention guide sequence [B, H*W, C]
        b_sz, c_sz, h_sz, w_sz = x_cond.shape
        struct_context = x_cond.view(b_sz, c_sz, h_sz * w_sz).permute(0, 2, 1)

        for i, j in zip(reversed(seq), reversed(seq_next)):
            t = (torch.ones(n) * i).to(x.device)
            t_next = (torch.ones(n) * j).to(x.device)
            at = compute_alpha(b, t.long())
            at_next = compute_alpha(b, t_next.long())

            xt = xs[-1].to(x.device)
            
            # CONCATENATE: Match the exact [Clear, Noisy] 6-channel front door your UNet expects
            x_in = torch.cat([x_cond, xt], dim=1)
            et = model(x_in, t)
            
            x0_t = (xt - et * (1 - at).sqrt()) / at.sqrt()
            x0_preds.append(x0_t)

            c1 = eta * ((1 - at / at_next) * (1 - at_next) / (1 - at)).sqrt()
            c2 = ((1 - at_next) - c1 ** 2).sqrt()
            xt_next = at_next.sqrt() * x0_t + c1 * torch.randn_like(x) + c2 * et
            xs.append(xt_next)

    return xs, x0_preds


def generalized_steps_overlapping(x, x_cond, seq, model, b, eta=0., corners=None, p_size=None):
    with torch.no_grad():
        n = x.size(0)
        seq_next = [-1] + list(seq[:-1])
        x0_preds = []
        xs = [x]

        for i, j in zip(reversed(seq), reversed(seq_next)):
            t = (torch.ones(n) * i).to(x.device)
            t_next = (torch.ones(n) * j).to(x.device)
            at = compute_alpha(b, t.long())
            at_next = compute_alpha(b, t_next.long())

            xt = xs[-1].to(x.device)

            et_sum = torch.zeros_like(xt)
            count_map = torch.zeros_like(xt)

            # Process patch windows smoothly
            for (hi, wi) in corners:
                xt_patch = xt[:, :, hi:hi + p_size, wi:wi + p_size]
                cond_patch = x_cond[:, :, hi:hi + p_size, wi:wi + p_size]
                
                # CONCATENATE: Match the [Clear, Noisy] patch orientation
                patch_in = torch.cat([cond_patch, xt_patch], dim=1)
                et_patch = model(patch_in, t)
                
                et_sum[:, :, hi:hi + p_size, wi:wi + p_size] += et_patch
                count_map[:, :, hi:hi + p_size, wi:wi + p_size] += 1.0

            et = et_sum / count_map
            x0_t = (xt - et * (1 - at).sqrt()) / at.sqrt()
            x0_preds.append(x0_t)

            c1 = eta * ((1 - at / at_next) * (1 - at_next) / (1 - at)).sqrt()
            c2 = ((1 - at_next) - c1 ** 2).sqrt()
            xt_next = at_next.sqrt() * x0_t + c1 * torch.randn_like(x) + c2 * et
            xs.append(xt_next)

    return xs, x0_preds