// tests/unit/test_shape.cpp

#include "daedalus/core/shape.hpp"
#include <gtest/gtest.h>

using namespace daedalus::core;

TEST(Shape, DefaultIsEmpty) {
    Shape s;
    EXPECT_EQ(s.rank(), 0);
    EXPECT_TRUE(s.is_scalar());
}

TEST(Shape, InitializerList) {
    Shape s{1, 3, 224, 224};
    EXPECT_EQ(s.rank(), 4);
    EXPECT_EQ(s[0], 1);
    EXPECT_EQ(s[1], 3);
    EXPECT_EQ(s[2], 224);
    EXPECT_EQ(s[3], 224);
}

TEST(Shape, NumElements_Static) {
    Shape s{2, 3, 4};
    auto ne = s.num_elements();
    ASSERT_TRUE(ne.has_value());
    EXPECT_EQ(*ne, 24);
}

TEST(Shape, NumElements_Dynamic) {
    Shape s{kDynamic, 3, 224, 224};
    EXPECT_FALSE(s.num_elements().has_value());
    EXPECT_TRUE(s.has_dynamic_dims());
}

TEST(Shape, FullyStatic) {
    EXPECT_TRUE(Shape({1, 2, 3}).fully_static());
    EXPECT_FALSE(Shape({1, kDynamic, 3}).fully_static());
}

TEST(Shape, ToString) {
    EXPECT_EQ(Shape({1, 3, 224, 224}).to_string(), "[1, 3, 224, 224]");
    EXPECT_EQ(Shape({kDynamic, 3}).to_string(), "[?, 3]");
    EXPECT_EQ(Shape{}.to_string(), "[]");
}

TEST(Shape, Equality) {
    EXPECT_EQ(Shape({1, 2}), Shape({1, 2}));
    EXPECT_NE(Shape({1, 2}), Shape({2, 1}));
}

TEST(Shape, WithBatch) {
    Shape s = Shape({1, 3, 224, 224}).with_batch(8);
    EXPECT_EQ(s[0], 8);
    EXPECT_EQ(s[1], 3);
}

TEST(Shape, DynamicBatchFactory) {
    Shape s = dynamic_batch({3, 224, 224});
    EXPECT_EQ(s.rank(), 4);
    EXPECT_EQ(s[0], kDynamic);
    EXPECT_EQ(s[1], 3);
}
