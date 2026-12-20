# nibbler-hub: one address for several models (src/hub/hub.cpp). Starts the server program of the model a request
# names, stops the one before it and passes requests through, streamed. Linux only for now.
add_executable(nibbler-hub hub.cpp)
if(WIN32)
    target_link_libraries(nibbler-hub PRIVATE fp4_net fp4_json)
else()
    find_package(CURL REQUIRED)
    target_link_libraries(nibbler-hub PRIVATE fp4_net fp4_json CURL::libcurl)
endif()
