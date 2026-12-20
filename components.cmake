# Every component folder of the project, in the order they are added. A component is a folder with its own
# CMakeLists.txt. Only the orchestrator edits this list; a new component is built with
#   build.cmd <name> <its folder>[+<the folders it needs>]
# until it is listed here.
set(FP4_ALL_COMPONENTS
    probe
    src/json
    tests/json
    src/net
    tests/net
    src/text
    tests/text
    src/chat
    tests/chat
    src/media
    tests/media
    src/server
    src/hub
    tests/server
    src/gpu
    src/model
    src/load
    tests/load
    src/kern/gdn
    tests/kern/gdn
    src/kern/qsa
    tests/kern/qsa
    src/kern/prod
    tests/kern/prod
    src/kern/moe
    tests/kern/moe
    src/kern/head
    tests/kern/head
    src/kern/hc
    tests/kern/hc
    src/kern/ple
    tests/kern/ple
    src/kern/draft
    tests/kern/draft
    src/vision
    tests/vision
    src/engine
    tests/engine
    tests/forward tests/forward/long tests/forward/vision tests/gate
)
# The hyper-connection kernel tests check the kernels cut for Qwen4; other geometries build src/kern/hc/generic.cu.
if(NIBBLER_MODEL_FLASH_NEXT)
    list(REMOVE_ITEM FP4_ALL_COMPONENTS tests/kern/hc)
endif()
