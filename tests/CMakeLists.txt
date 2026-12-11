add_executable(BasicTensor test_basic_tensor.c)
add_executable(BasicAuxTensor test_basic_aux_tensor.c)
add_executable(AuxTensorOps test_aux_tensor_ops.c)

target_link_libraries(BasicTensor PRIVATE cdl)
target_link_libraries(BasicAuxTensor PRIVATE cdl)
target_link_libraries(AuxTensorOps PRIVATE cdl)

add_test(NAME BasicTensor COMMAND BasicTensor)
add_test(NAME BasicAuxTensor COMMAND BasicAuxTensor)
add_test(NAME AuxTensorOps COMMAND AuxTensorOps)
