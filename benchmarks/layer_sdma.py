"""Per-layer H2D adapter for the pinned, page-first MLA baseline."""


def layer_indices(tokens, page_size, layers, slot):
    # [page, layer, token] -> [page * layers + slot, 0, token].
    # Compute only one displacement per page, preserving every token offset.
    pages = tokens.reshape(-1, page_size)
    shift = (pages[:, :1] // page_size * (layers - 1) + slot) * page_size
    return (pages + shift).reshape(-1)


def _page_view(host):
    # Slicing host[:, layer] would have a non-contiguous inter-page stride.
    return host.view(-1, 1, *host.shape[2:])


def transfer_layer(pool, host_indices, device_indices, layer_id, direction, sdma):
    """Queue this layer's components on the current L2 stream before its event."""
    native = pool._native_buffers
    ps = pool.page_size
    if (
        sdma.host_memory_backend() != "none"
        or not pool.pin_memory
        or pool.layout != "page_first_kv_split"
        or native.v.numel()
        or native.index_k.shape[2] != ps
        or host_indices.device.type != "cpu"
        or device_indices.device.type != "cpu"
    ):
        raise ValueError("Layer SDMA requires pinned packed MLA pages and CPU indices")

    binding = pool._npu_layer_bindings[layer_id]

    def copy(host, device, slot, scales=None, host_scales=None):
        sdma.transfer_kv_dim_exchange(
            device_indices=device_indices,
            host_indices=layer_indices(host_indices, ps, host.shape[1], slot),
            device_k=device,
            host_k=_page_view(host),
            device_v=native.v,
            host_v=pool.v_buffer,
            device_index_k_scale=sdma._scale_view(scales),
            host_index_k_scale=_page_view(sdma._scale_view(host_scales))
            if host_scales is not None
            else None,
            page_size=ps,
            direction=direction,
            impl="aclrt",
        )

    copy(pool.k_buffer, binding["device_k"], pool._host_layer_by_controller[layer_id])
    if binding["device_index_k"] is not None:
        # A compact IndexShare pool has a different page stride and layer map.
        copy(
            pool.index_k_buffer,
            binding["device_index_k"],
            native.index_layer_indices.index(layer_id),
            binding["device_index_k_scale"],
            pool.index_k_scale_buffer,
        )
